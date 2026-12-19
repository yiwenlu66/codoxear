#!/usr/bin/env bash
# Docker-isolated behavioral verifier for filesystem path completion: the
# composer's path picker AND Tab completion in path *fields* (file viewer path,
# New Session cwd).
#
# The application image is built from a Git archive of a committed ref (HEAD by
# default), never the editable checkout. A throwaway container HOME holds both
# the Pi session and a deliberately small fixture tree. Host Chromium is driven
# through agent-browser against only the container's loopback-published port.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/docker_path_completion_verify.sh [commit]

Builds [commit] (default HEAD) from a Git archive and behaviorally verifies the
composer path-completion API and UI in Docker. Artifacts, including screenshots,
API bodies, browser snapshots, and container diagnostics remain in a fresh
/tmp/codoxear-path-completion-results.* directory.

Environment:
  CODOXEAR_PATH_COMPLETION_VERIFY_PORT       Loopback port (default 19684; never 8743)
  CODOXEAR_PATH_COMPLETION_VERIFY_IMAGE      Docker image tag override
  CODOXEAR_PATH_COMPLETION_VERIFY_PASSWORD   Login password override
  PI_INTERCOM_TEST_PACKAGE                   Installed pi-intercom package (default: global npm root)
USAGE
}

case "${1:-}" in
  -h|--help|help) usage; exit 0 ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
target_ref="${1:-HEAD}"
target_commit="$(git -C "$repo_root" rev-parse --verify "${target_ref}^{commit}")" || {
  echo "unable to resolve commit: $target_ref" >&2
  exit 2
}
short_commit="$(git -C "$repo_root" rev-parse --short=12 "$target_commit")"
port="${CODOXEAR_PATH_COMPLETION_VERIFY_PORT:-19684}"
password="${CODOXEAR_PATH_COMPLETION_VERIFY_PASSWORD:-docker-path-completion-verify-password}"
image="${CODOXEAR_PATH_COMPLETION_VERIFY_IMAGE:-codoxear-path-completion-verify:${short_commit}}"
container="codoxear-path-completion-verify-${short_commit}-${port}"
source_pi_agent="$HOME/.pi/agent"
root="$(mktemp -d /tmp/codoxear-path-completion-verify.XXXXXX)"
artifacts="$(mktemp -d /tmp/codoxear-path-completion-results.XXXXXX)"
home_dir="$root/home"
browser_session="codoxear-path-completion-${short_commit}-$$"
phone_browser_session="codoxear-path-completion-phone-${short_commit}-$$"
phone_args="--blink-settings=primaryPointerType=2"
readonly root artifacts home_dir browser_session phone_browser_session phone_args
readonly -a docker=(sudo docker)

if [[ "$port" == "8743" ]]; then
  echo "refusing live Codoxear port 8743" >&2
  exit 2
fi
if [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
  echo "CODOXEAR_PATH_COMPLETION_VERIFY_PORT must be a TCP port, got: $port" >&2
  exit 2
fi
if [[ -n "${CODEXEAR_APP_DIR:-}${CODEX_WEB_APP_DIR:-}" ]]; then
  echo "refusing host app-dir override; unset CODEXEAR_APP_DIR and CODEX_WEB_APP_DIR" >&2
  exit 2
fi
if [[ ! -r "$source_pi_agent/models.json" || ! -r "$source_pi_agent/settings.json" ]]; then
  echo "Pi models.json and settings.json are required under $source_pi_agent" >&2
  exit 2
fi
if ! command -v agent-browser >/dev/null; then
  echo "agent-browser is required" >&2
  exit 2
fi
pi_package="${PI_INTERCOM_TEST_PACKAGE:-}"
if [[ -z "$pi_package" ]]; then
  if [[ -f "$HOME/.npm-global/lib/node_modules/pi-intercom/broker/broker.ts" ]]; then
    pi_package="$HOME/.npm-global/lib/node_modules/pi-intercom"
  else
    npm_root="$(npm root -g 2>/dev/null || true)"
    pi_package="${npm_root:+$npm_root/pi-intercom}"
  fi
fi
if [[ -z "$pi_package" || ! -f "$pi_package/broker/broker.ts" || ! -f "$pi_package/broker/client.ts" ]]; then
  echo "missing installed pi-intercom package (set PI_INTERCOM_TEST_PACKAGE)" >&2
  exit 2
fi
readonly pi_package
readonly helper_source="$repo_root/tests/intercom_mention_peers.mjs"
if [[ ! -r "$helper_source" ]]; then
  echo "missing helper: $helper_source" >&2
  exit 2
fi
stream_port="$(python3 - <<'PYPORT'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PYPORT
)"
readonly stream_port
if [[ "$stream_port" == "$port" || "$stream_port" == "8743" ]]; then
  echo "stream port collided with the server port: $stream_port" >&2
  exit 2
fi

browser() {
  AGENT_BROWSER_SESSION="$browser_session" agent-browser "$@"
}

# A separate session is required because Chromium's coarse-pointer setting is a
# browser launch flag, not a page setting. `set device` supplies the iPhone 15
# Pro viewport/DPR; AGENT_BROWSER_ARGS supplies the Blink pointer mode. The stream
# port exposes agent-browser's own CDP touch injection to the host verifier.
phone_browser() {
  AGENT_BROWSER_SESSION="$phone_browser_session" \
    AGENT_BROWSER_ARGS="$phone_args" \
    AGENT_BROWSER_STREAM_PORT="$stream_port" \
    agent-browser "$@"
}

phone_evalv() {
  phone_browser eval "$1" --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["result"])'
}

phone_wait_js() {
  local condition="$1" attempts="${2:-80}"
  for _ in $(seq 1 "$attempts"); do
    if [[ "$(phone_evalv "$condition" 2>/dev/null)" == "True" ]]; then return 0; fi
    sleep 0.25
  done
  return 1
}

capture_phone_picker() {
  phone_browser eval "$picker_eval" --json > "$artifacts/$1.json" 2>&1 || fail "phone picker snapshot failed: $1"
}

# Small host-side WebSocket client for agent-browser's stream server, which
# forwards `input_touch` to raw CDP Input.dispatchTouchEvent.
write_touch_client() {
  cat > "$root/stream_touch.mjs" <<'NODETOUCH'
const [port, xs, ys] = process.argv.slice(2);
const x = Number(xs);
const y = Number(ys);
if (!port || !Number.isFinite(x) || !Number.isFinite(y)) {
  console.error('usage: stream_touch.mjs <port> <x> <y>');
  process.exit(2);
}
const ws = new WebSocket(`ws://127.0.0.1:${port}`);
let error = null;
const timer = setTimeout(() => {
  console.error(JSON.stringify({ ok: false, reason: 'timeout', x, y }));
  process.exit(3);
}, 8000);
ws.addEventListener('message', (event) => {
  try {
    const message = JSON.parse(event.data);
    if (message && message.type === 'error') error = String(message.message || 'stream error');
  } catch {
    // screencast frames and status frames are ignored
  }
});
await new Promise((resolve, reject) => {
  ws.addEventListener('open', resolve, { once: true });
  ws.addEventListener('error', (failure) => reject(failure), { once: true });
});
ws.send(JSON.stringify({ type: 'input_touch', eventType: 'touchStart', touchPoints: [{ x, y, id: 1 }] }));
await new Promise((resolve) => setTimeout(resolve, 60));
ws.send(JSON.stringify({ type: 'input_touch', eventType: 'touchEnd', touchPoints: [] }));
await new Promise((resolve) => setTimeout(resolve, 250));
clearTimeout(timer);
ws.close();
if (error) {
  console.error(JSON.stringify({ ok: false, reason: error, x, y }));
  process.exit(4);
}
console.log(JSON.stringify({ ok: true, x, y }));
NODETOUCH
}

capture_container_diagnostics() {
  "${docker[@]}" logs "$container" > "$artifacts/server-container.log" 2>&1 || true
  "${docker[@]}" exec "$container" sh -lc '
    printf "HOME=%s\\n" "$HOME"
    printf "APP_DIR=%s\\n" "$(python3 -c "from codoxear.util import default_app_dir; print(default_app_dir())")"
    printf -- "--- fixture tree ---\\n"
    find "$HOME/path-completion-fixture" -maxdepth 3 -printf "%y %p\\n" 2>/dev/null || true
    printf -- "--- socks metadata ---\\n"
    find "$HOME/.local/share/codoxear/socks" -maxdepth 1 -type f -name "*.json" -exec sh -c '\''echo --- "$1"; cat "$1"'\'' _ {} \; 2>/dev/null || true
    printf -- "--- Pi session logs ---\\n"
    find "$HOME/.pi/agent/sessions" -type f -name "*.jsonl" -printf "%p\\n" 2>/dev/null || true
    printf -- "--- intercom peers registry ---\\n"
    cat "$HOME/intercom-peers.json" 2>/dev/null || true
    printf -- "--- intercom peer received messages ---\\n"
    cat "$HOME/intercom-peer-received.jsonl" 2>/dev/null || true
    printf -- "--- intercom broker log ---\\n"
    cat "$HOME/intercom-broker.log" 2>/dev/null || true
    printf -- "--- intercom peers log ---\\n"
    cat "$HOME/intercom-peers.log" 2>/dev/null || true
    printf -- "--- intercom pids ---\\n"
    printf "broker=%s peers=%s\\n" "$(cat "$HOME/intercom-broker.pid" 2>/dev/null || true)" "$(cat "$HOME/intercom-peers.pid" 2>/dev/null || true)"
  ' > "$artifacts/isolation-and-socks.txt" 2>&1 || true
  "${docker[@]}" exec "$container" sh -lc 'cat "$HOME/pi-bootstrap.log" "$HOME/broker.log"' > "$artifacts/pi-and-broker.log" 2>&1 || true
  # The container home is a host bind mount; capture the peer records while it
  # still exists so failures remain diagnosable after cleanup.
  cp "$home_dir/intercom-peers.json" "$artifacts/intercom-peers.json" 2>/dev/null || true
  cp "$home_dir/intercom-peer-received.jsonl" "$artifacts/intercom-peer-received.jsonl" 2>/dev/null || true
}

cleanup() {
  capture_container_diagnostics
  phone_browser close >/dev/null 2>&1 || true
  browser close >/dev/null 2>&1 || true
  "${docker[@]}" rm -f "$container" >/dev/null 2>&1 || true
  "${docker[@]}" rmi "$image" >/dev/null 2>&1 || true
  /bin/rm -rf "$root"
}
trap cleanup EXIT

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

copy_pi_config() {
  umask 077
  mkdir -p "$home_dir/.pi/agent" "$home_dir/.local/share"
  local name
  for name in models.json models-store.json auth.json settings.json trust.json anthropic-context-management.json; do
    if [[ -r "$source_pi_agent/$name" ]]; then
      install -m 600 "$source_pi_agent/$name" "$home_dir/.pi/agent/$name"
    fi
  done
  # The mention-link scenario sends one real prompt, so the container Pi needs
  # the configured API-key file dependency (the picker scenarios never did).
  # Copy only literal `!cat` reads under the agent dir; never execute commands.
  python3 - "$source_pi_agent" "$home_dir/.pi/agent" <<'PYKEY'
import json, pathlib, re, shutil, sys
source, target = map(pathlib.Path, sys.argv[1:])
models = json.loads((source / "models.json").read_text())
for provider in models.get("providers", {}).values():
    value = provider.get("apiKey", "")
    match = re.fullmatch(r"!cat ~/.pi/agent/([A-Za-z0-9._/-]+)", value) if isinstance(value, str) else None
    if not match:
        continue
    src = (source / match[1]).resolve()
    if not src.is_relative_to(source.resolve()) or not src.is_file():
        raise SystemExit("configured Pi API-key file dependency unavailable")
    dst = target / match[1]
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    dst.chmod(0o600)
PYKEY
  # Keep provider/model defaults, not the host's package auto-install workflow.
  python3 - "$home_dir/.pi/agent/settings.json" <<'PYSETTINGS'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
settings = json.loads(p.read_text()) if p.exists() else {}
for key in ("packages", "extensions", "skills", "promptTemplates"):
    settings[key] = []
settings["defaultProjectTrust"] = "always"
p.write_text(json.dumps(settings))
PYSETTINGS
}

wait_for_server() { # attempts
  local url="http://127.0.0.1:${port}/api/me"
  local status
  for _ in $(seq 1 "${1:-120}"); do
    status="$(curl -sS -o /dev/null -w '%{http_code}' "$url" 2>/dev/null || true)"
    [[ "$status" == "401" ]] && return 0
    sleep 1
  done
  return 1
}

api_get() { # cookie path output
  curl -sS -b "$1" -o "$3" -w '%{http_code}' "http://127.0.0.1:${port}$2"
}

api_complete() { # path output
  local raw_path="$1" output="$2"
  curl -sS -G -b "$root/cookies.txt" -o "$output" -w '%{http_code}' \
    --data-urlencode "path=$raw_path" --data-urlencode 'limit=50' \
    "http://127.0.0.1:${port}/api/sessions/${session_id}/file/complete"
}

api_complete_mention() { # path output
  local raw_path="$1" output="$2"
  curl -sS -G -b "$root/cookies.txt" -o "$output" -w '%{http_code}' \
    --data-urlencode "path=$raw_path" --data-urlencode 'limit=50' \
    --data-urlencode 'mention=1' \
    "http://127.0.0.1:${port}/api/sessions/${session_id}/file/complete"
}

wait_for_pi_session() { # output path
  local output="$1"
  for _ in $(seq 1 120); do
    local status
    status="$(api_get "$root/cookies.txt" /api/sessions "$output" || true)"
    if [[ "$status" == "200" ]] && python3 - "$output" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
rows = payload.get("sessions") if isinstance(payload, dict) else []
raise SystemExit(0 if any(isinstance(row, dict) and row.get("agent_backend") == "pi" and isinstance(row.get("session_id"), str) for row in rows) else 1)
PY
    then
      return 0
    fi
    sleep 1
  done
  return 1
}

picker_eval='(() => {
  const picker = document.querySelector("#modelPicker");
  const visible = (node) => Boolean(node) && getComputedStyle(node).display !== "none" && getComputedStyle(node).visibility !== "hidden" && node.getBoundingClientRect().width > 0 && node.getBoundingClientRect().height > 0;
  const rect = (node) => {
    if (!node) return null;
    const r = node.getBoundingClientRect();
    return { left: r.left, right: r.right, top: r.top, bottom: r.bottom, width: r.width, height: r.height };
  };
  const options = Array.from(picker?.querySelectorAll(".modelPickerOption") || []);
  const peers = Array.from(picker?.querySelectorAll(".pathPickerOption[data-picker-kind=\"peer\"]") || []);
  const files = Array.from(picker?.querySelectorAll(".pathPickerOption:not([data-picker-kind=\"peer\"])") || []);
  const statuses = Array.from(picker?.querySelectorAll("[data-picker-kind=\"peer-status\"]") || []);
  const providers = Array.from(picker?.querySelectorAll(".modelPickerProvider") || []);
  const peerPoint = (index) => {
    const node = peers[index];
    if (!node) return null;
    const r = node.getBoundingClientRect();
    return { x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2) };
  };
  const statusPoint = (index) => {
    const node = statuses[index];
    if (!node) return null;
    const r = node.getBoundingClientRect();
    return { x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2) };
  };
  const optionKind = (node) => node.getAttribute("data-picker-kind") || (node.classList.contains("peerPickerOption") ? "peer" : "file");
  const viewport = {
    width: innerWidth,
    height: innerHeight,
    coarse: matchMedia("(pointer: coarse)").matches,
    hoverNone: matchMedia("(hover: none)").matches,
    hoverHover: matchMedia("(hover: hover)").matches,
    scrollWidth: document.documentElement.scrollWidth,
    bodyScrollWidth: document.body.scrollWidth,
  };
  return {
    value: document.querySelector("#msg")?.value ?? null,
    caret: document.querySelector("#msg")?.selectionStart ?? null,
    pickerVisible: visible(picker),
    ariaLabel: picker?.getAttribute("aria-label") ?? null,
    header: providers.length ? providers[0].textContent : null,
    providers: providers.map((node) => ({ text: node.textContent, kind: node.getAttribute("data-picker-kind") ?? null })),
    options: options.map((node) => ({ text: node.textContent, active: node.classList.contains("active"), kind: optionKind(node) })),
    optionKinds: options.map((node) => optionKind(node)),
    pathOptions: files.map((node) => ({ text: node.textContent, active: node.classList.contains("active") })),
    peerOptions: peers.map((node) => ({
      text: node.textContent,
      label: node.querySelector(".modelPickerOptionLabel")?.textContent ?? null,
      meta: node.querySelector(".modelPickerOptionMeta")?.textContent ?? null,
      title: node.title ?? null,
      active: node.classList.contains("active"),
      id: node.id ?? null,
      scrollWidth: node.scrollWidth,
      clientWidth: node.clientWidth,
      whiteSpace: getComputedStyle(node).whiteSpace,
      overflowWrap: getComputedStyle(node).overflowWrap || getComputedStyle(node).wordBreak,
    })),
    peerPoints: peers.map((_, index) => peerPoint(index)),
    statusRows: statuses.map((node) => ({
      text: node.textContent,
      tagName: node.tagName,
      className: typeof node.className === "string" ? node.className : "",
      role: node.getAttribute("role"),
      disabled: typeof node.disabled === "boolean" ? node.disabled : null,
      pointerEvents: getComputedStyle(node).pointerEvents,
    })),
    statusPoints: statuses.map((_, index) => statusPoint(index)),
    viewport,
    pickerRect: rect(picker),
    peerRects: peers.map((node) => rect(node)),
    overflow: {
      document: document.documentElement.scrollWidth > innerWidth + 1 || document.body.scrollWidth > innerWidth + 1,
      picker: Boolean(picker && (picker.getBoundingClientRect().left < -1 || picker.getBoundingClientRect().right > innerWidth + 1)),
    },
  };
})()'


capture_picker() { # artifact basename
  browser eval "$picker_eval" --json > "$artifacts/$1.json" 2>&1 || fail "browser picker snapshot failed: $1"
}

evalv() { browser eval "$1" --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["result"])'; }

wait_js() { # condition attempts
  local condition="$1" attempts="${2:-80}"
  for _ in $(seq 1 "$attempts"); do
    if [[ "$(evalv "$condition" 2>/dev/null)" == "True" ]]; then return 0; fi
    sleep 0.25
  done
  return 1
}

wait_for_picker() { # artifact basename wait milliseconds
  sleep "${2:-1}"
  capture_picker "$1"
}

copy_pi_config
write_touch_client

# Build from the immutable requested revision. app.bundle.js is deliberately
# regenerated in the throwaway archive because this feature's source commit
# precedes generated bundle updates; the editable checkout is never written.
build_context="$root/build-context"
mkdir -p "$build_context/docker"
git -C "$repo_root" archive --format=tar "$target_commit" | tar -x -C "$build_context"
install -m 644 "$repo_root/docker/verify.Dockerfile" "$build_context/docker/verify.Dockerfile"
install -m 644 "$helper_source" "$build_context/tests/intercom_mention_peers.mjs"
# Package the installed pi-intercom outside node_modules so the container runs
# the real broker/client without depending on the image's npm tree. The package
# is layered into the throwaway context; the editable checkout is never written.
mkdir -p "$build_context/pi-intercom-package"
( cd "$pi_package" && tar --exclude='node_modules' -cf - . ) | tar -xf - -C "$build_context/pi-intercom-package"
test -f "$build_context/pi-intercom-package/broker/broker.ts"
test -f "$build_context/pi-intercom-package/broker/client.ts"
printf '\n!codoxear/static/dist/\n!codoxear/static/dist/app.bundle.js\n!pi-intercom-package/**\n!tests/intercom_mention_peers.mjs\n' >> "$build_context/.dockerignore"
npx --yes esbuild "$build_context/codoxear/static/app.js" --bundle --minify \
  --outfile="$build_context/codoxear/static/dist/app.bundle.js" --format=esm \
  > "$artifacts/esbuild.log" 2>&1 || fail "esbuild bundle rebuild failed; see $artifacts/esbuild.log"
"${docker[@]}" build --file "$build_context/docker/verify.Dockerfile" --tag "$image" "$build_context" \
  > "$artifacts/docker-build.log" 2>&1 || fail "Docker image build failed; see $artifacts/docker-build.log"

"${docker[@]}" rm -f "$container" >/dev/null 2>&1 || true
"${docker[@]}" run --detach \
  --name "$container" \
  --publish "127.0.0.1:${port}:${port}" \
  --env HOME=/home/tester \
  --env CODEX_WEB_PASSWORD="$password" \
  --env CODEX_WEB_HOST=0.0.0.0 \
  --env CODEX_WEB_PORT="$port" \
  --env CODEX_WEB_DEFAULT_AGENT_BACKEND=pi \
  --env PI_INTERCOM_TEST_PACKAGE=/workspace/pi-intercom-package \
  --env CODOXEAR_OAR_INTERCOM_NO_SPAWN=1 \
  --env PYTHONPATH=/workspace \
  --env PYTHONDONTWRITEBYTECODE=1 \
  --mount "type=bind,src=$home_dir,dst=/home/tester" \
  --workdir /workspace \
  "$image" bash -c '
    set -eu
    cd /workspace
    export PYTHONPATH=/workspace
    fixture="$HOME/path-completion-fixture"
    mkdir -p "$fixture/subdir" "$fixture/my dir"
    # Separate tree for the path-field Tab scenarios: a unique match, a shared
    # prefix, and a sibling that must never be offered.
    mkdir -p "$HOME/tab-cwd-fixture/alpha/inner" "$HOME/tab-cwd-fixture/alpine" "$HOME/tab-cwd-fixture/beta"
    mkdir -p "$HOME/tab-cwd-fixture/__pycache__" "$HOME/tab-cwd-fixture/node_modules"
    : > "$fixture/plain.txt"
    : > "$fixture/.hidden"
    : > "$fixture/subdir/child.txt"
    : > "$fixture/my dir/space-child.txt"
    pi --offline --no-extensions --no-skills --no-prompt-templates --no-context-files \
      --session-id docker-path-completion-verify-session -p "Initialize isolated path-completion verification session." \
      >"$HOME/pi-bootstrap.log" 2>&1 || true
    # The bootstrap above creates exactly one session; do not depend on how the
    # installed Pi names the file (a `--session-id` request is a hint, and Pi has
    # changed the naming before), just take the newest log it wrote.
    session_log="$(find "$HOME/.pi/agent/sessions" -type f -name "*.jsonl" 2>/dev/null | head -1)"
    test -n "$session_log"
    CODEX_WEB_AGENT_BACKEND=pi CODEX_WEB_OWNER=web PI_BIN=pi PI_OFFLINE=1 \
      codoxear-broker --cwd "$fixture" -- \
        --offline --no-extensions --no-skills --no-prompt-templates --no-context-files \
        --session "$session_log" >"$HOME/broker.log" 2>&1 &
    for _ in $(seq 1 120); do
      meta="$(find "$HOME/.local/share/codoxear/socks" -maxdepth 1 -type f -name "*.json" -print -quit 2>/dev/null || true)"
      if test -n "$meta" && grep -Eq "\\\"session_id\\\"[[:space:]]*:[[:space:]]*\\\"[^\\\"]+\\\"" "$meta"; then break; fi
      sleep 1
    done
    test -n "${meta:-}" && grep -Eq "\\\"session_id\\\"[[:space:]]*:[[:space:]]*\\\"[^\\\"]+\\\"" "$meta"
    # Real intercom broker plus long-lived real peers, seeded before the server
    # starts so every completion request sees the fixed peer registry.
    node --experimental-transform-types "$PI_INTERCOM_TEST_PACKAGE/broker/broker.ts" \
      >"$HOME/intercom-broker.log" 2>&1 &
    echo $! > "$HOME/intercom-broker.pid"
    for _ in $(seq 1 100); do
      test -S "$HOME/.pi/agent/intercom/broker.sock" && break
      sleep 0.1
    done
    test -S "$HOME/.pi/agent/intercom/broker.sock"
    CODOXEAR_OAR_INTERCOM_NO_SPAWN=1 node --experimental-transform-types \
      /workspace/tests/intercom_mention_peers.mjs >"$HOME/intercom-peers.log" 2>&1 &
    echo $! > "$HOME/intercom-peers.pid"
    for _ in $(seq 1 300); do
      test -s "$HOME/intercom-peers.json" && break
      sleep 0.1
    done
    test -s "$HOME/intercom-peers.json"
    exec python3 -m codoxear.server
  ' > "$artifacts/container-id.txt" || fail "container start failed"

# The container's own body boots an offline Pi session and a broker before it
# execs the server, which occasionally needs longer than the first window; capture
# its logs here, while it still exists, so a slow or failed boot is diagnosable
# instead of just absent from the later cleanup capture.
if ! wait_for_server 240; then
  "${docker[@]}" logs "$container" > "$artifacts/container-start-logs.txt" 2>&1 || true
  "${docker[@]}" ps -a --format '{{.Names}} {{.Status}}' > "$artifacts/container-start-ps.txt" 2>&1 || true
  fail "isolated server did not become reachable"
fi
curl -fsS -c "$root/cookies.txt" -H 'Content-Type: application/json' \
  --data "$(python3 -c 'import json,sys; print(json.dumps({"password": sys.argv[1]}))' "$password")" \
  "http://127.0.0.1:${port}/api/login" > "$artifacts/login.json" || fail "API login failed"
wait_for_pi_session "$artifacts/api-sessions.json" || fail "offline Pi session did not appear"

session_id="$(python3 - "$artifacts/api-sessions.json" <<'PY'
import json, sys
for row in json.load(open(sys.argv[1], encoding="utf-8")).get("sessions", []):
    if isinstance(row, dict) and row.get("agent_backend") == "pi" and isinstance(row.get("session_id"), str):
        print(row["session_id"])
        break
else:
    raise SystemExit("no Pi session id")
PY
)" || fail "could not select Pi session"
printf '%s\n' "$session_id" > "$artifacts/session-id.txt"
card_selector="#sessions .session[data-session-id=\"${session_id}\"]"
cp "$home_dir/intercom-peers.json" "$artifacts/intercom-peers.json" || fail "container did not publish its intercom peer registry"

# ============================ API PHASE ============================
printf '%s\n' "$(api_complete '/' "$artifacts/api-root.json")" > "$artifacts/api-root.status"
printf '%s\n' "$(api_complete './' "$artifacts/api-cwd.json")" > "$artifacts/api-cwd.status"
printf '%s\n' "$(api_complete './.' "$artifacts/api-hidden.json")" > "$artifacts/api-hidden.status"
printf '%s\n' "$(api_complete './pln' "$artifacts/api-fuzzy.json")" > "$artifacts/api-fuzzy.status"
printf '%s\n' "$(api_complete '../' "$artifacts/api-parent.json")" > "$artifacts/api-parent.status"
printf '%s\n' "$(api_complete '~/' "$artifacts/api-home.json")" > "$artifacts/api-home.status"
printf '%s\n' "$(api_complete '/etc/ho' "$artifacts/api-etc-hosts.json")" > "$artifacts/api-etc-hosts.status"
printf '%s\n' "$(api_complete '' "$artifacts/api-mention-cwd.json")" > "$artifacts/api-mention-cwd.status"
printf '%s\n' "$(api_complete 'pln' "$artifacts/api-mention-fragment.json")" > "$artifacts/api-mention-fragment.status"
# Mention (`@`) requests opt into intercom peers with `mention=1`.
printf '%s\n' "$(api_complete_mention '' "$artifacts/api-mention-targets-empty.json")" > "$artifacts/api-mention-targets-empty.status"
printf '%s\n' "$(api_complete_mention 'orion' "$artifacts/api-mention-orion.json")" > "$artifacts/api-mention-orion.status"
printf '%s\n' "$(api_complete_mention 'twin' "$artifacts/api-mention-twin.json")" > "$artifacts/api-mention-twin.status"
printf '%s\n' "$(api_complete_mention 'plain' "$artifacts/api-mention-plain.json")" > "$artifacts/api-mention-plain.status"
printf '%s\n' "$(api_complete_mention 'self' "$artifacts/api-mention-self.json")" > "$artifacts/api-mention-self.status"
printf '%s\n' "$(curl -sS -b "$root/cookies.txt" -o "$artifacts/api-missing-path.json" -w '%{http_code}' "http://127.0.0.1:${port}/api/sessions/${session_id}/file/complete?limit=50")" > "$artifacts/api-missing-path.status"
printf '%s\n' "$(curl -sS -G -b "$root/cookies.txt" -o "$artifacts/api-unknown.json" -w '%{http_code}' --data-urlencode 'path=./' "http://127.0.0.1:${port}/api/sessions/no-such-session/file/complete")" > "$artifacts/api-unknown.status"

python3 - "$artifacts" <<'PY' > "$artifacts/api-checks.json"
import json, sys
from collections import Counter
from pathlib import Path

artifacts = Path(sys.argv[1])
def body(name):
    try: return json.loads((artifacts / name).read_text(encoding="utf-8"))
    except Exception as exc: return {"read_error": str(exc)}
def status(name):
    try: return (artifacts / name).read_text(encoding="utf-8").strip()
    except Exception as exc: return f"read_error: {exc}"
def entries(name):
    value = body(name)
    return value.get("entries", []) if isinstance(value, dict) else []
def names(name): return [entry.get("name") for entry in entries(name) if isinstance(entry, dict)]
def match(name, needle): return any(entry.get("name") == needle for entry in entries(name) if isinstance(entry, dict))
def peers_of(name):
    value = body(name)
    return value.get("peers", []) if isinstance(value, dict) else []
def peer_ids(name): return [row.get("id") for row in peers_of(name) if isinstance(row, dict)]
def has_peer_keys(name):
    value = body(name)
    return (not isinstance(value, dict)) or any(key in value for key in ("peers", "peers_status", "peers_truncated"))

registry = json.loads((artifacts / "intercom-peers.json").read_text(encoding="utf-8"))
registered = registry["peers"]
registered_rows = list(registered.values())
non_self_keys = [key for key in registry["order"] if not key.startswith("self_")]
non_self_rows = [registered[key] for key in non_self_keys]
non_self_ids = {row["id"] for row in non_self_rows}
self_rows = [registered[key] for key in registry["order"] if key.startswith("self_")]
self_ids = {row["id"] for row in self_rows}
self_names = {row["name"] for row in self_rows if row.get("name")}
all_names = [row.get("name") for row in registered_rows if row.get("name")]
name_counts = Counter(name.casefold() for name in all_names)
all_ids = {row["id"] for row in registered_rows}

def expected_pick(row):
    name = row.get("name")
    if name and not any(ch.isspace() for ch in name) and name_counts[name.casefold()] == 1 and name not in all_ids:
        return name, "name"
    return row["id"], "id"

expected_pick_by_id = {row["id"]: expected_pick(row) for row in registered_rows}
required_peer_keys = {"id", "short_id", "name", "label", "completion", "completion_kind", "cwd", "same_cwd", "model", "status"}
empty_peers = peers_of("api-mention-targets-empty.json")
empty_peer_ids = {row.get("id") for row in empty_peers if isinstance(row, dict)}
empty_peer_names = [row.get("label") for row in empty_peers if isinstance(row, dict)]
mention_artifacts = (
    "api-mention-targets-empty.json", "api-mention-orion.json", "api-mention-twin.json",
    "api-mention-plain.json", "api-mention-self.json",
)
mention_ok = all(
    status(name.replace(".json", ".status")) == "200"
    and isinstance(body(name), dict)
    and body(name).get("ok") is True
    and isinstance(body(name).get("entries"), list)
    and isinstance(body(name).get("peers"), list)
    and body(name).get("peers_status") == "ok"
    and body(name).get("peers_truncated") is False
    for name in mention_artifacts
)
twin_ids = sorted(row["id"] for row in non_self_rows if (row.get("name") or "").casefold() == "twin-agent")
twin_response = peers_of("api-mention-twin.json")
plain_peers = peers_of("api-mention-plain.json")
homonym_id = registered["homonym"]["id"]
cwd_entries = set(names("api-cwd.json"))
mention_entries = set(names("api-mention-targets-empty.json"))

def peer_by_id(peer_list, peer_id):
    return next((row for row in peer_list if isinstance(row, dict) and row.get("id") == peer_id), None)

cwd = body("api-cwd.json")
home = body("api-home.json")
checks = {
    "cwd_listing_shape": status("api-cwd.status") == "200" and cwd.get("ok") is True and cwd.get("dir") == "/home/tester/path-completion-fixture" and isinstance(cwd.get("truncated"), bool),
    "cwd_lists_fixture_and_hides_dotfile": {"subdir", "my dir", "plain.txt"}.issubset(set(names("api-cwd.json"))) and ".hidden" not in names("api-cwd.json"),
    "directories_have_slashed_completion": all(any(entry.get("name") == item and entry.get("is_dir") is True and entry.get("completion") == f"./{item}/" for entry in entries("api-cwd.json")) for item in ("subdir", "my dir")),
    "dot_fragment_exposes_hidden": status("api-hidden.status") == "200" and match("api-hidden.json", ".hidden"),
    "fuzzy_fragment_filters_plain_file": status("api-fuzzy.status") == "200" and names("api-fuzzy.json") == ["plain.txt"],
    "parent_listing_includes_fixture": status("api-parent.status") == "200" and body("api-parent.json").get("dir") == "/home/tester" and match("api-parent.json", "path-completion-fixture"),
    "home_listing_includes_fixture": status("api-home.status") == "200" and home.get("dir") == "/home/tester" and match("api-home.json", "path-completion-fixture"),
    "absolute_etc_fragment_matches_hosts": status("api-etc-hosts.status") == "200" and body("api-etc-hosts.json").get("dir") == "/etc" and match("api-etc-hosts.json", "hosts"),
    "root_listing_shape": status("api-root.status") == "200" and body("api-root.json").get("ok") is True and isinstance(body("api-root.json").get("entries"), list),
    "unknown_session_is_404": status("api-unknown.status") == "404",
    "mention_empty_token_lists_cwd": status("api-mention-cwd.status") == "200" and body("api-mention-cwd.json").get("dir") == "/home/tester/path-completion-fixture" and any(entry.get("name") == "subdir" and entry.get("completion") == "subdir/" and entry.get("is_dir") is True for entry in entries("api-mention-cwd.json")),
    "mention_slashless_fragment_narrows": status("api-mention-fragment.status") == "200" and names("api-mention-fragment.json") == ["plain.txt"] and entries("api-mention-fragment.json")[0].get("completion") == "plain.txt",
    "missing_path_parameter_is_400": status("api-missing-path.status") == "400",
    "file_only_prefixes_have_no_peer_keys": all(
        not has_peer_keys(name)
        for name in ("api-cwd.json", "api-parent.json", "api-home.json", "api-root.json",
                     "api-etc-hosts.json", "api-mention-cwd.json", "api-mention-fragment.json")
    ),
    "mention_responses_shape": mention_ok,
    "mention_peer_fields_and_short_id": bool(empty_peers) and all(
        required_peer_keys <= set(row)
        and isinstance(row.get("id"), str)
        and row.get("short_id") == row["id"][:8]
        and isinstance(row.get("label"), str) and bool(row["label"].strip())
        and isinstance(row.get("completion"), str) and bool(row["completion"])
        and not row["completion"].startswith("@")
        and row.get("completion_kind") in {"name", "id"}
        and isinstance(row.get("same_cwd"), bool)
        for row in empty_peers if isinstance(row, dict)
    ),
    "mention_lists_exactly_the_registered_peers": empty_peer_ids == non_self_ids and len(empty_peers) == len(non_self_rows),
    "mention_completion_rules": all(
        row.get("id") in expected_pick_by_id
        and row.get("completion") == expected_pick_by_id[row["id"]][0]
        and row.get("completion_kind") == expected_pick_by_id[row["id"]][1]
        for row in empty_peers if isinstance(row, dict)
    ),
    "mention_uniques_and_fallbacks": (
        (peer_by_id(empty_peers, registered["pi_shaped"]["id"]) or {}).get("completion") == "orion-peer"
        and (peer_by_id(empty_peers, registered["pi_shaped"]["id"]) or {}).get("completion_kind") == "name"
        and (peer_by_id(empty_peers, registered["oar_partner"]["id"]) or {}).get("completion") == "oar-partner"
        and (peer_by_id(empty_peers, registered["oar_partner"]["id"]) or {}).get("completion_kind") == "name"
        and (peer_by_id(empty_peers, registered["external"]["id"]) or {}).get("completion") == "terminal-cli"
        and (peer_by_id(empty_peers, registered["external"]["id"]) or {}).get("completion_kind") == "name"
        and all(
            (peer_by_id(empty_peers, registered[key]["id"]) or {}).get("completion") == registered[key]["id"]
            and (peer_by_id(empty_peers, registered[key]["id"]) or {}).get("completion_kind") == "id"
            for key in ("twin_a", "twin_b", "blank", "spaced")
        )
        and (peer_by_id(empty_peers, homonym_id) or {}).get("completion") == "plain.txt"
        and (peer_by_id(empty_peers, homonym_id) or {}).get("completion_kind") == "name"
        and (peer_by_id(empty_peers, registered["subdir_peer"]["id"]) or {}).get("completion") == "subdir"
        and (peer_by_id(empty_peers, registered["subdir_peer"]["id"]) or {}).get("completion_kind") == "name"
    ),
    "mention_same_cwd_ordering": (
        [bool(row.get("same_cwd")) for row in empty_peers if isinstance(row, dict)] == sorted([bool(row.get("same_cwd")) for row in empty_peers if isinstance(row, dict)], reverse=True)
        and any(row.get("id") == registered["external"]["id"] and row.get("same_cwd") is False for row in empty_peers if isinstance(row, dict))
        and any(row.get("id") == registered["pi_shaped"]["id"] and row.get("same_cwd") is True for row in empty_peers if isinstance(row, dict))
    ),
    "mention_file_and_peer_homonym_separate": (
        any(row.get("id") == homonym_id and row.get("name") == "plain.txt" for row in empty_peers if isinstance(row, dict))
        and any(entry.get("name") == "plain.txt" and entry.get("completion") == "plain.txt" for entry in entries("api-mention-targets-empty.json") if isinstance(entry, dict))
    ),
    "mention_excludes_selected_self": (
        not (empty_peer_ids & self_ids)
        and not any(name in self_names for name in empty_peer_names)
        and not any(row.get("id") in self_ids or row.get("name") in self_names for row in empty_peers if isinstance(row, dict))
        and peer_ids("api-mention-self.json") == []
    ),
    "mention_query_filters_peers": (
        peer_ids("api-mention-orion.json") == [registered["pi_shaped"]["id"]]
        and sorted(peer_ids("api-mention-twin.json")) == twin_ids
        and len(twin_response) == len(twin_ids)
        and all(row.get("completion") == row.get("id") and row.get("completion_kind") == "id" for row in twin_response if isinstance(row, dict))
        and any(row.get("id") == homonym_id and row.get("completion") == "plain.txt" for row in plain_peers if isinstance(row, dict))
        and any(entry.get("name") == "plain.txt" for entry in entries("api-mention-plain.json") if isinstance(entry, dict))
    ),
    "mention_keeps_file_entries": {"subdir", "my dir", "plain.txt"}.issubset(mention_entries) and mention_entries == cwd_entries,
}
print(json.dumps({"checks": checks, "observed": {"cwd": cwd, "hidden": body("api-hidden.json"), "fuzzy": body("api-fuzzy.json"), "parent": body("api-parent.json"), "home": home, "etc": body("api-etc-hosts.json"), "root": body("api-root.json"), "unknown": body("api-unknown.json"), "mentionCwd": body("api-mention-cwd.json"), "mentionFragment": body("api-mention-fragment.json"), "mentionEmpty": body("api-mention-targets-empty.json"), "mentionOrion": body("api-mention-orion.json"), "mentionTwin": body("api-mention-twin.json"), "mentionPlain": body("api-mention-plain.json"), "mentionSelf": body("api-mention-self.json"), "missingPath": body("api-missing-path.json"), "peersRegistry": registry}, "pass": all(checks.values())}, indent=2))
PY
python3 -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$artifacts/api-checks.json" || fail "API phase failed; see $artifacts/api-checks.json"

# ============================ UI PHASE =============================
app_url="http://127.0.0.1:${port}/"
browser open "$app_url" > "$artifacts/ui-open.txt" 2>&1 || fail "browser could not open app"
browser errors --clear --json > "$artifacts/browser-errors-before.json" 2>&1 || true
browser console --clear --json > "$artifacts/browser-console-before.json" 2>&1 || true
browser fill '#pw' "$password" > "$artifacts/ui-login-fill.txt" 2>&1 || fail "login form did not render"
browser click '#loginBtn' > "$artifacts/ui-login-click.txt" 2>&1 || fail "login button did not render"
browser wait 3000 > "$artifacts/ui-login-settle.txt" 2>&1 || fail "browser did not settle after login"
browser click "$card_selector" > "$artifacts/ui-select-session.txt" 2>&1 || fail "session card did not render"
browser wait 1200 > /dev/null 2>&1 || true

# `./` opens a path picker whose header is the resolved session cwd.
browser focus '#msg' > "$artifacts/ui-focus-composer.txt" 2>&1 || fail "composer did not render"
browser type '#msg' './' > "$artifacts/ui-type-dot-slash.txt" 2>&1 || fail "could not type ./"
wait_for_picker ui-01-dot-slash 1
browser screenshot --full "$artifacts/ui-01-dot-slash.png" > "$artifacts/ui-01-dot-slash-screenshot.txt" 2>&1 || true

# A trailing fragment narrows the listing.
browser keyboard type 'pln' > "$artifacts/ui-type-fragment.txt" 2>&1 || fail "could not type fragment"
wait_for_picker ui-02-fragment 1

# Navigate to subdir with ArrowDown (my dir is alphabetically first), drill
# with Tab, then accept its child file with Enter.
browser fill '#msg' './' > "$artifacts/ui-reset-dot-slash.txt" 2>&1 || fail "could not reset composer"
wait_for_picker ui-03-before-drill 1
browser press ArrowDown > "$artifacts/ui-arrow-subdir.txt" 2>&1 || fail "ArrowDown failed"
capture_picker ui-04-subdir-active
browser press Tab > "$artifacts/ui-tab-drill.txt" 2>&1 || fail "Tab drill failed"
wait_for_picker ui-05-subdir-children 1
browser screenshot --full "$artifacts/ui-05-subdir-children.png" > "$artifacts/ui-05-subdir-children-screenshot.txt" 2>&1 || true
browser press Enter > "$artifacts/ui-enter-file.txt" 2>&1 || fail "Enter file acceptance failed"
wait_for_picker ui-06-file-accepted 0.4
browser screenshot --full "$artifacts/ui-06-file-accepted.png" > "$artifacts/ui-06-file-accepted-screenshot.txt" 2>&1 || true

# The accepted file is a draft. Reload and reselect through the real UI;
# browser-side/session draft restoration must retain the completed path.
browser wait 1800 > /dev/null 2>&1 || true
browser open "$app_url" > "$artifacts/ui-path-draft-reload.txt" 2>&1 || fail "reload after path acceptance failed"
browser wait 3000 > /dev/null 2>&1 || true
browser click "$card_selector" > "$artifacts/ui-path-draft-reselect.txt" 2>&1 || fail "could not reselect session after reload"
browser wait 1400 > /dev/null 2>&1 || true
capture_picker ui-07-path-draft-reloaded
browser screenshot --full "$artifacts/ui-07-path-draft-reloaded.png" > "$artifacts/ui-07-path-draft-reloaded-screenshot.txt" 2>&1 || true

# An accepted directory containing a space retains the anchored token span and
# lists its child rather than treating the space as a new ordinary token.
browser fill '#msg' './my' > "$artifacts/ui-spacey-query.txt" 2>&1 || fail "could not type spacey directory query"
wait_for_picker ui-08-spacey-option 1
browser press Tab > "$artifacts/ui-spacey-tab.txt" 2>&1 || fail "Tab spacey directory acceptance failed"
wait_for_picker ui-09-spacey-children 1
browser screenshot --full "$artifacts/ui-09-spacey-children.png" > "$artifacts/ui-09-spacey-children-screenshot.txt" 2>&1 || true

# Index-zero slash preserves the command picker; a slash after whitespace is
# an absolute-path token and therefore has a path-picker header for /.
browser fill '#msg' '/' > "$artifacts/ui-index-zero-slash.txt" 2>&1 || fail "could not type index-zero slash"
wait_for_picker ui-10-index-zero-slash 0.5
browser fill '#msg' ' /e' > "$artifacts/ui-mid-message-absolute.txt" 2>&1 || fail "could not type absolute path token"
wait_for_picker ui-11-mid-message-absolute 1
browser screenshot --full "$artifacts/ui-11-mid-message-absolute.png" > "$artifacts/ui-11-mid-message-absolute-screenshot.txt" 2>&1 || true

# URLs are ordinary text, not a path token. Esc closes a path picker, while a
# subsequent input opens it again. A physical click near the left text inset
# moves the caret out of the active token and closes the picker.
browser fill '#msg' 'https://example.com' > "$artifacts/ui-url-nontrigger.txt" 2>&1 || fail "could not type URL"
wait_for_picker ui-12-url-nontrigger 0.5
browser fill '#msg' './' > "$artifacts/ui-escape-source.txt" 2>&1 || fail "could not type escape source"
wait_for_picker ui-13-before-escape 1
browser press Escape > "$artifacts/ui-escape.txt" 2>&1 || fail "Escape failed"
wait_for_picker ui-14-after-escape 0.3
browser keyboard type 'p' > "$artifacts/ui-reopen-after-escape.txt" 2>&1 || fail "could not retype after Escape"
wait_for_picker ui-15-reopened 1
browser fill '#msg' './plain.txt' > "$artifacts/ui-caret-source.txt" 2>&1 || fail "could not type caret source"
wait_for_picker ui-16-before-caret-click 1
browser eval '(() => { const r = document.querySelector("#msg").getBoundingClientRect(); return { x: Math.round(r.left + 2), y: Math.round(r.top + r.height / 2) }; })()' --json > "$artifacts/ui-caret-click-point.json" 2>&1 || fail "could not get composer geometry"
read -r click_x click_y < <(python3 - "$artifacts/ui-caret-click-point.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
point = payload["data"]["result"]
print(point["x"], point["y"])
PY
)
browser mouse move "$click_x" "$click_y" > "$artifacts/ui-caret-click.txt" 2>&1 || fail "physical caret move failed"
browser mouse down left >> "$artifacts/ui-caret-click.txt" 2>&1 || fail "physical caret press failed"
browser mouse up left >> "$artifacts/ui-caret-click.txt" 2>&1 || fail "physical caret release failed"
wait_for_picker ui-17-after-caret-click 0.5
browser screenshot --full "$artifacts/ui-17-after-caret-click.png" > "$artifacts/ui-17-after-caret-click-screenshot.txt" 2>&1 || true
# ---------------------------------------------------------------------------
# `@` mentions: the same picker anchored at the session cwd, with the marker
# kept in the inserted text; an email local part never triggers it; a no-match
# listing must not swallow Enter; and the sent message renders a working link.
# ---------------------------------------------------------------------------
browser fill '#msg' '@' > "$artifacts/ui-mention-open.txt" 2>&1 || fail "could not type bare @"
wait_for_picker ui-18-mention-open 1
browser screenshot --full "$artifacts/ui-18-mention-open.png" > "$artifacts/ui-18-mention-open-screenshot.txt" 2>&1 || true
browser keyboard type 'pln' > "$artifacts/ui-mention-fragment.txt" 2>&1 || fail "could not type mention fragment"
wait_for_picker ui-19-mention-fragment 1
browser press Enter > "$artifacts/ui-mention-accept.txt" 2>&1 || fail "Enter mention acceptance failed"
wait_for_picker ui-20-mention-accepted 0.4
browser screenshot --full "$artifacts/ui-20-mention-accepted.png" > "$artifacts/ui-20-mention-accepted-screenshot.txt" 2>&1 || true

browser fill '#msg' 'foo@bar' > "$artifacts/ui-mention-email.txt" 2>&1 || fail "could not type email token"
wait_for_picker ui-21-mention-email 0.5

browser fill '#msg' 'mail @zzz' > "$artifacts/ui-mention-nomatch.txt" 2>&1 || fail "could not type no-match mention"
wait_for_picker ui-22-mention-nomatch 0.6
browser press Enter > "$artifacts/ui-mention-enter.txt" 2>&1 || fail "Enter on a no-match mention failed"
browser eval '(() => ({ value: document.querySelector("#msg").value }))()' --json > "$artifacts/ui-23-mention-enter.json" 2>&1 || fail "could not read composer after no-match Enter"

# ---------------------------------------------------------------------------
# Intercom `@` peers: one mixed picker response renders a generic Intercom
# group before files; unique names insert @name; duplicate/blank/whitespace
# names insert the full broker ID; selection is text only (never a send or an
# intercom message); path prefixes stay file-only.
# ---------------------------------------------------------------------------
browser fill '#msg' '../' > "$artifacts/ui-peer-prefix-parent.txt" 2>&1 || fail "could not type parent prefix"
wait_for_picker ui-peer-prefix-parent 0.9
browser fill '#msg' '~/' > "$artifacts/ui-peer-prefix-home.txt" 2>&1 || fail "could not type home prefix"
wait_for_picker ui-peer-prefix-home 0.9

api_get "$root/cookies.txt" "/api/sessions/${session_id}/messages/tail?limit=50" "$artifacts/messages-before-peer-ui.json" > "$artifacts/messages-before-peer-ui.status"
browser eval '(() => ({ userRows: document.querySelectorAll(".msg-row.user").length, pendingRows: document.querySelectorAll(".msg-row[data-pending]").length }))()' --json > "$artifacts/ui-peer-dom-before.json" 2>&1 || fail "could not snapshot transcript rows before peer selection"

browser fill '#msg' '@orion' > "$artifacts/ui-peer-enter-source.txt" 2>&1 || fail "could not type orion mention"
wait_js "document.querySelector('#msg').value === '@orion' && document.querySelectorAll('#modelPicker [data-picker-kind=\"peer\"]').length === 1" 80 || fail "orion peer row did not appear"
capture_picker ui-peer-enter-before
browser screenshot --full "$artifacts/ui-peer-enter-before.png" > "$artifacts/ui-peer-enter-before-screenshot.txt" 2>&1 || true
browser press Enter > "$artifacts/ui-peer-enter.txt" 2>&1 || fail "Enter peer acceptance failed"
wait_for_picker ui-peer-enter-after 0.4
browser screenshot --full "$artifacts/ui-peer-enter-after.png" > "$artifacts/ui-peer-enter-after-screenshot.txt" 2>&1 || true

# Pointer selection of the real OarIntercom peer.
browser fill '#msg' '@oar' > "$artifacts/ui-peer-pointer-source.txt" 2>&1 || fail "could not type oar mention"
wait_js "document.querySelector('#msg').value === '@oar' && document.querySelectorAll('#modelPicker [data-picker-kind=\"peer\"]').length === 1" 80 || fail "oar peer row did not appear"
capture_picker ui-peer-pointer-before
read -r peer_x peer_y < <(python3 - "$artifacts/ui-peer-pointer-before.json" <<'PYPOINT'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
points = payload["data"]["result"].get("peerPoints") or []
if not points or not isinstance(points[0], dict):
    raise SystemExit("no peer point")
print(points[0]["x"], points[0]["y"])
PYPOINT
) || fail "could not compute peer option point"
browser mouse move "$peer_x" "$peer_y" > "$artifacts/ui-peer-pointer.txt" 2>&1 || fail "peer pointer move failed"
browser mouse down left >> "$artifacts/ui-peer-pointer.txt" 2>&1 || fail "peer pointer press failed"
browser mouse up left >> "$artifacts/ui-peer-pointer.txt" 2>&1 || fail "peer pointer release failed"
wait_for_picker ui-peer-pointer-after 0.5
browser screenshot --full "$artifacts/ui-peer-pointer-after.png" > "$artifacts/ui-peer-pointer-after-screenshot.txt" 2>&1 || true

# Duplicate-name pair: Enter takes the first full ID, pointer takes the second.
browser fill '#msg' '@twin' > "$artifacts/ui-peer-twin-source.txt" 2>&1 || fail "could not type twin mention"
wait_js "document.querySelector('#msg').value === '@twin' && document.querySelectorAll('#modelPicker [data-picker-kind=\"peer\"]').length === 2" 80 || fail "duplicate-name peer rows did not appear"
capture_picker ui-peer-twin-before
browser press Enter > "$artifacts/ui-peer-twin-enter.txt" 2>&1 || fail "Enter duplicate peer acceptance failed"
wait_for_picker ui-peer-twin-enter 0.4
browser fill '#msg' '@twin' > "$artifacts/ui-peer-twin-pointer-source.txt" 2>&1 || fail "could not retype twin mention"
wait_js "document.querySelector('#msg').value === '@twin' && document.querySelectorAll('#modelPicker [data-picker-kind=\"peer\"]').length === 2" 80 || fail "duplicate-name peer rows did not reappear"
capture_picker ui-peer-twin-pointer-before
read -r twin_x twin_y < <(python3 - "$artifacts/ui-peer-twin-pointer-before.json" <<'PYPOINT'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
points = payload["data"]["result"].get("peerPoints") or []
if len(points) < 2 or not isinstance(points[1], dict):
    raise SystemExit("no second peer point")
print(points[1]["x"], points[1]["y"])
PYPOINT
) || fail "could not compute duplicate peer option point"
browser mouse move "$twin_x" "$twin_y" > "$artifacts/ui-peer-twin-pointer.txt" 2>&1 || fail "duplicate peer pointer move failed"
browser mouse down left >> "$artifacts/ui-peer-twin-pointer.txt" 2>&1 || fail "duplicate peer pointer press failed"
browser mouse up left >> "$artifacts/ui-peer-twin-pointer.txt" 2>&1 || fail "duplicate peer pointer release failed"
wait_for_picker ui-peer-twin-pointer-after 0.5

# Self peers (exact thread_id and Pi pid) never enter the menu.
browser fill '#msg' '@self' > "$artifacts/ui-peer-self-source.txt" 2>&1 || fail "could not type self mention"
wait_for_picker ui-peer-self 0.9

# File/peer homonym: both rows exist in separate groups.
browser fill '#msg' '@plain' > "$artifacts/ui-peer-homonym-source.txt" 2>&1 || fail "could not type homonym mention"
wait_for_picker ui-peer-homonym 0.9
browser screenshot --full "$artifacts/ui-peer-homonym.png" > "$artifacts/ui-peer-homonym-screenshot.txt" 2>&1 || true

# Files stay first: a directory homonym peer must not take the default Enter.
browser fill '#msg' '@sub' > "$artifacts/ui-peer-dir-source.txt" 2>&1 || fail "could not type directory homonym mention"
wait_js "document.querySelector('#msg').value === '@sub' && document.querySelectorAll('#modelPicker .pathPickerOption[data-picker-kind=\"peer\"]').length >= 1 && Array.from(document.querySelectorAll('#modelPicker .pathPickerOption:not([data-picker-kind=\"peer\"])')).some((n) => String(n.textContent).trim().startsWith('subdir/'))" 80 || fail "directory homonym rows did not appear"
capture_picker ui-peer-dir-before
browser screenshot --full "$artifacts/ui-peer-dir-before.png" > "$artifacts/ui-peer-dir-before-screenshot.txt" 2>&1 || true
browser press Enter > "$artifacts/ui-peer-dir-enter.txt" 2>&1 || fail "Enter directory homonym acceptance failed"
wait_js "document.querySelector('#msg').value === '@subdir/' && document.querySelectorAll('#modelPicker .pathPickerOption:not([data-picker-kind=\"peer\"])').length === 1 && String(document.querySelector('#modelPicker .pathPickerOption:not([data-picker-kind=\"peer\"])').textContent).trim() === 'child.txt'" 80 || fail "directory homonym did not drill into subdir"
capture_picker ui-peer-dir-after
browser screenshot --full "$artifacts/ui-peer-dir-after.png" > "$artifacts/ui-peer-dir-after-screenshot.txt" 2>&1 || true

# No selection sent anything or delivered an intercom message.
browser wait 600 > /dev/null 2>&1 || true
api_get "$root/cookies.txt" "/api/sessions/${session_id}/messages/tail?limit=50" "$artifacts/messages-after-peer-ui.json" > "$artifacts/messages-after-peer-ui.status"
browser eval '(() => ({ userRows: document.querySelectorAll(".msg-row.user").length, pendingRows: document.querySelectorAll(".msg-row[data-pending]").length }))()' --json > "$artifacts/ui-peer-dom-after.json" 2>&1 || fail "could not snapshot transcript rows after peer selection"
journal_bytes="$("${docker[@]}" exec "$container" sh -lc "f=\"\$HOME/.local/share/codoxear/send_journal/${session_id}.jsonl\"; if test -s \"\$f\"; then wc -c < \"\$f\"; else echo 0; fi" | tr -d '[:space:]')"
printf '%s\n' "${journal_bytes:-0}" > "$artifacts/ui-peer-send-journal-bytes.txt"
peer_received_bytes="$(wc -c < "$home_dir/intercom-peer-received.jsonl" 2>/dev/null || echo 0)"
printf '%s\n' "${peer_received_bytes//[[:space:]]/}" > "$artifacts/ui-peer-received-bytes.txt"

browser fill '#msg' '@plain.txt' > "$artifacts/ui-mention-send-source.txt" 2>&1 || fail "could not fill mention message"
wait_for_picker ui-mention-send-source 0.4
browser click '#sendBtn' > "$artifacts/ui-mention-send.txt" 2>&1 || fail "could not send mention message"
wait_js 'Boolean(document.querySelector(".msg-row.user a.inlineFileLink[data-file-path$=\"/plain.txt\"]"))' 120 || fail "mention did not render as a file link"
browser eval '(() => { const link = document.querySelector(".msg-row.user a.inlineFileLink[data-file-path$=\"/plain.txt\"]"); return { text: link ? link.textContent : null, kind: link ? link.getAttribute("data-file-kind") : null, path: link ? link.getAttribute("data-file-path") : null, pendingLink: Boolean(link && link.closest(".msg-row[data-pending]")) }; })()' --json > "$artifacts/ui-24-mention-link.json" 2>&1 || fail "could not read mention link"
browser screenshot --full "$artifacts/ui-24-mention-link.png" > "$artifacts/ui-24-mention-link-screenshot.txt" 2>&1 || true
browser eval '(() => { const link = document.querySelector(".msg-row.user a.inlineFileLink[data-file-path$=\"/plain.txt\"]"); if (!link) return false; link.click(); return true; })()' > "$artifacts/ui-mention-link-click.txt" 2>&1 || fail "mention link click failed"
wait_js 'document.querySelector("#fileViewer") && getComputedStyle(document.querySelector("#fileViewer")).display !== "none" && String(document.querySelector("#filePickerInput").value).endsWith("plain.txt")' 80 || fail "mention link did not open the viewer on plain.txt"
browser eval '(() => ({ viewerDisplay: getComputedStyle(document.querySelector("#fileViewer")).display, path: document.querySelector("#filePickerInput").value, status: document.querySelector("#fileStatus").textContent }))()' --json > "$artifacts/ui-25-mention-viewer.json" 2>&1 || fail "could not read the viewer after the mention click"
browser screenshot --full "$artifacts/ui-25-mention-viewer.png" > "$artifacts/ui-25-mention-viewer-screenshot.txt" 2>&1 || true

# ---------------------------------------------------------------------------
# TAB FIELD PHASE: Tab fills a path *field* (file viewer picker, New Session
# cwd) from the listing that was prefetched while typing. It never opens a file,
# never inserts a guess, and never traps the key: with nothing to complete the
# browser's own focus move happens.
# ---------------------------------------------------------------------------
picker_field_eval='(() => {
  const input = document.querySelector("#filePickerInput");
  const active = document.activeElement;
  const menu = document.querySelector("#filePickerMenu");
  return {
    value: input ? input.value : null,
    focused: Boolean(input && active === input),
    activeId: active ? (active.id || active.tagName) : null,
    menuOpen: Boolean(menu && menu.classList.contains("open")),
    rows: Array.from(menu ? menu.querySelectorAll(".fileMenuItem") : []).map((node) => node.textContent),
  };
})()'
cwd_field_eval='(() => {
  const input = document.querySelector("#newSessionCwdInput");
  const active = document.activeElement;
  const menu = document.querySelector("#newSessionCwdMenu");
  return {
    value: input ? input.value : null,
    focused: Boolean(input && active === input),
    activeId: active ? (active.id || active.tagName) : null,
    rows: Array.from(menu ? menu.querySelectorAll("[role=option]") : []).map((node) => node.title),
    activeRow: menu && menu.querySelector("[role=option].active") ? menu.querySelector("[role=option].active").title : null,
  };
})()'

browser click '#fileCloseBtn' > "$artifacts/ui-tab-close-viewer.txt" 2>&1 || true
browser click '#fileBtn' > "$artifacts/ui-tab-open-picker.txt" 2>&1 || fail "file picker button missing"
browser wait 800 > /dev/null 2>&1 || true

# The real gesture: type and press Tab with NO pause. The answer is not on the
# wire yet, so this is the case that used to do nothing at all.
browser fill '#filePickerInput' 'my' > "$artifacts/ui-tab-picker-immediate-typed.txt" 2>&1 || fail "could not type an immediate picker prefix"
browser press Tab > "$artifacts/ui-tab-picker-immediate.txt" 2>&1 || fail "immediate Tab in the picker failed"
browser wait 900 > /dev/null 2>&1 || true
browser eval "$picker_field_eval" --json > "$artifacts/ui-37-picker-immediate.json" 2>&1 || fail "could not read the immediate picker state"

# A unique directory match completes and keeps focus in the field.
browser fill '#filePickerInput' 'subd' > "$artifacts/ui-tab-picker-typed.txt" 2>&1 || fail "could not type a picker prefix"
browser wait 700 > /dev/null 2>&1 || true
browser eval "$picker_field_eval" --json > "$artifacts/ui-26-picker-typed.json" 2>&1 || fail "could not read typed picker state"
browser press Tab > "$artifacts/ui-tab-picker-complete.txt" 2>&1 || fail "Tab in the picker failed"
browser wait 800 > /dev/null 2>&1 || true
browser eval "$picker_field_eval" --json > "$artifacts/ui-27-picker-complete.json" 2>&1 || fail "could not read completed picker state"
browser screenshot --full "$artifacts/ui-27-picker-complete.png" > "$artifacts/ui-27-picker-complete-screenshot.txt" 2>&1 || true

# A completed file name is a real path: Enter opens it.
browser fill '#filePickerInput' 'plai' > "$artifacts/ui-tab-picker-file-typed.txt" 2>&1 || fail "could not type a file prefix"
browser wait 700 > /dev/null 2>&1 || true
browser press Tab > "$artifacts/ui-tab-picker-file-complete.txt" 2>&1 || fail "Tab on a file prefix failed"
browser wait 500 > /dev/null 2>&1 || true
browser eval "$picker_field_eval" --json > "$artifacts/ui-28-picker-file.json" 2>&1 || fail "could not read completed file state"
browser press Enter > "$artifacts/ui-tab-picker-file-open.txt" 2>&1 || fail "Enter after Tab failed"
browser wait 1500 > /dev/null 2>&1 || true
browser eval '(() => ({ path: document.querySelector("#filePickerInput") ? document.querySelector("#filePickerInput").value : null, status: document.querySelector("#fileStatus") ? document.querySelector("#fileStatus").textContent : null, viewer: document.querySelector("#fileViewer") ? getComputedStyle(document.querySelector("#fileViewer")).display : null }))()' --json > "$artifacts/ui-29-picker-opened.json" 2>&1 || fail "could not read the opened file"

# Nothing to complete: Tab stays native, so focus leaves the field.
browser click '#filePickerInput' > "$artifacts/ui-tab-picker-refocus.txt" 2>&1 || true
browser fill '#filePickerInput' 'zzzz' > "$artifacts/ui-tab-picker-nomatch.txt" 2>&1 || fail "could not type a no-match prefix"
browser wait 700 > /dev/null 2>&1 || true
browser press Tab > "$artifacts/ui-tab-picker-nomatch-tab.txt" 2>&1 || fail "Tab on a no-match prefix failed"
browser wait 400 > /dev/null 2>&1 || true
browser eval "$picker_field_eval" --json > "$artifacts/ui-30-picker-nomatch.json" 2>&1 || fail "could not read the no-match picker state"

browser click '#fileCloseBtn' > "$artifacts/ui-tab-close-viewer-again.txt" 2>&1 || true
browser click '#newBtn' > "$artifacts/ui-tab-new-session.txt" 2>&1 || fail "new session button missing"
browser wait 700 > /dev/null 2>&1 || true

# The same immediate gesture in the dialog, with a prefix this session has never
# typed (a warm listing would hide the bug).
browser fill '#newSessionCwdInput' '/home/tester/tab-cwd-fixture/be' > "$artifacts/ui-tab-cwd-immediate-typed.txt" 2>&1 || fail "could not type an immediate cwd prefix"
browser press Tab > "$artifacts/ui-tab-cwd-immediate.txt" 2>&1 || fail "immediate Tab in the cwd field failed"
browser wait 900 > /dev/null 2>&1 || true
browser eval "$cwd_field_eval" --json > "$artifacts/ui-38-cwd-immediate.json" 2>&1 || fail "could not read the immediate cwd state"

# A visible list is a selection surface: a value with nothing to complete by
# prefix (a directory followed by "/") must not send Tab out of the field — it
# takes the top row, which is what Enter would take.
browser fill '#newSessionCwdInput' '/home/tester/tab-cwd-fixture/' > "$artifacts/ui-tab-cwd-top-row-typed.txt" 2>&1 || fail "could not type a listed directory"
browser wait 900 > /dev/null 2>&1 || true
browser press Tab > "$artifacts/ui-tab-cwd-top-row.txt" 2>&1 || fail "Tab on a listed directory failed"
browser wait 900 > /dev/null 2>&1 || true
browser eval "$cwd_field_eval" --json > "$artifacts/ui-43-cwd-top-row.json" 2>&1 || fail "could not read the top-row state"

# The same gesture must give the same answer cold and warm: an arrow pressed
# before the listing has rows is an intent, honoured when the rows arrive, so
# ArrowDown+Tab cannot fall back to the prefix completion just because the user
# was quick.
browser fill '#newSessionCwdInput' '/home/tester/tab-cwd-fixture/al' > "$artifacts/ui-tab-cwd-arrow-cold-typed.txt" 2>&1 || fail "could not type before a cold arrow"
browser press ArrowDown > "$artifacts/ui-tab-cwd-arrow-cold-down.txt" 2>&1 || fail "cold ArrowDown failed"
browser press Tab > "$artifacts/ui-tab-cwd-arrow-cold-tab.txt" 2>&1 || fail "cold ArrowDown+Tab failed"
browser wait 1200 > /dev/null 2>&1 || true
browser eval "$cwd_field_eval" --json > "$artifacts/ui-41-cwd-arrow-cold.json" 2>&1 || fail "could not read the cold arrow state"

browser fill '#newSessionCwdInput' '/home/tester/tab-cwd-fixture/al' > "$artifacts/ui-tab-cwd-arrow-warm-typed.txt" 2>&1 || fail "could not type before a warm arrow"
browser wait 1000 > /dev/null 2>&1 || true
browser press ArrowDown > "$artifacts/ui-tab-cwd-arrow-warm-down.txt" 2>&1 || fail "warm ArrowDown failed"
browser press Tab > "$artifacts/ui-tab-cwd-arrow-warm-tab.txt" 2>&1 || fail "warm ArrowDown+Tab failed"
browser wait 800 > /dev/null 2>&1 || true
browser eval "$cwd_field_eval" --json > "$artifacts/ui-42-cwd-arrow-warm.json" 2>&1 || fail "could not read the warm arrow state"

# A unique directory completes with its separator, and the menu now lists what is
# inside it: Tab is a drill, not just text entry.
browser fill '#newSessionCwdInput' '/home/tester/tab-cwd-fixture/alph' > "$artifacts/ui-tab-cwd-typed.txt" 2>&1 || fail "could not type a cwd prefix"
browser wait 900 > /dev/null 2>&1 || true
browser eval "$cwd_field_eval" --json > "$artifacts/ui-31-cwd-typed.json" 2>&1 || fail "could not read typed cwd state"
browser press Tab > "$artifacts/ui-tab-cwd-complete.txt" 2>&1 || fail "Tab in the cwd field failed"
browser wait 900 > /dev/null 2>&1 || true
browser eval "$cwd_field_eval" --json > "$artifacts/ui-32-cwd-complete.json" 2>&1 || fail "could not read completed cwd state"
browser screenshot --full "$artifacts/ui-32-cwd-complete.png" > "$artifacts/ui-32-cwd-complete-screenshot.txt" 2>&1 || true

# The completion finishes the name, so the NEXT Tab has nothing left to finish: it
# leaves the field instead of drilling into the directory's first child (the
# reported bug: a completed `codox` then Tab walked into `…/__pycache__`).
browser press Tab > "$artifacts/ui-tab-cwd-second-tab.txt" 2>&1 || fail "second Tab after a completion failed"
browser wait 600 > /dev/null 2>&1 || true
browser eval "$cwd_field_eval" --json > "$artifacts/ui-44-cwd-second-tab.json" 2>&1 || fail "could not read the state after the second Tab"

# Artifact directories are never suggested (nor browsable): the fixture contains
# a __pycache__ beside the real project directories.
browser fill '#newSessionCwdInput' '/home/tester/tab-cwd-fixture/' > "$artifacts/ui-tab-cwd-noise-typed.txt" 2>&1 || fail "could not type the fixture root"
browser wait 900 > /dev/null 2>&1 || true
browser eval "$cwd_field_eval" --json > "$artifacts/ui-45-cwd-noise.json" 2>&1 || fail "could not read the noise-filtered listing"

# A value that already ends with "/" has no fragment to extend, but a directory
# with exactly one child is unambiguous — and that must hold cold, from the
# listing, not from whatever the menu happened to render.
browser fill '#newSessionCwdInput' '/home/tester/tab-cwd-fixture/alpha/' > "$artifacts/ui-tab-cwd-singleton-typed.txt" 2>&1 || fail "could not type a single-entry directory"
browser press Tab > "$artifacts/ui-tab-cwd-singleton.txt" 2>&1 || fail "Tab on a single-entry directory failed"
browser wait 900 > /dev/null 2>&1 || true
browser eval "$cwd_field_eval" --json > "$artifacts/ui-39-cwd-singleton.json" 2>&1 || fail "could not read the single-entry state"

# A late decision must not steal focus back from where the user moved on to.
browser fill '#newSessionCwdInput' '/home/tester/tab-cwd-fixture/zzzz' > "$artifacts/ui-tab-cwd-late-typed.txt" 2>&1 || fail "could not type a no-match value"
browser press Tab > "$artifacts/ui-tab-cwd-late.txt" 2>&1 || fail "Tab on a no-match value failed"
browser click '#newSessionModelInput' > "$artifacts/ui-tab-cwd-late-move.txt" 2>&1 || fail "could not move focus to the model field"
browser wait 1200 > /dev/null 2>&1 || true
browser eval "$cwd_field_eval" --json > "$artifacts/ui-40-cwd-late.json" 2>&1 || fail "could not read the late-decision state"

# A shared prefix completes only as far as the names agree.
browser fill '#newSessionCwdInput' '/home/tester/tab-cwd-fixture/al' > "$artifacts/ui-tab-cwd-shared-typed.txt" 2>&1 || fail "could not type a shared prefix"
browser wait 900 > /dev/null 2>&1 || true
browser press Tab > "$artifacts/ui-tab-cwd-shared.txt" 2>&1 || fail "Tab on a shared prefix failed"
browser wait 500 > /dev/null 2>&1 || true
browser eval "$cwd_field_eval" --json > "$artifacts/ui-33-cwd-shared.json" 2>&1 || fail "could not read the shared-prefix state"

# Shift+Tab is never completion.
browser fill '#newSessionCwdInput' '/home/tester/tab-cwd-fixture/alph' > "$artifacts/ui-tab-cwd-shift-typed.txt" 2>&1 || fail "could not type before Shift+Tab"
browser wait 900 > /dev/null 2>&1 || true
browser press Shift+Tab > "$artifacts/ui-tab-cwd-shift.txt" 2>&1 || fail "Shift+Tab failed"
browser wait 400 > /dev/null 2>&1 || true
browser eval "$cwd_field_eval" --json > "$artifacts/ui-34-cwd-shift.json" 2>&1 || fail "could not read the Shift+Tab state"

# A row the arrow keys picked is taken, and the field keeps focus.
browser fill '#newSessionCwdInput' '/home/tester/tab-cwd-fixture/' > "$artifacts/ui-tab-cwd-row-typed.txt" 2>&1 || fail "could not type a directory listing query"
browser wait 900 > /dev/null 2>&1 || true
browser press ArrowDown > "$artifacts/ui-tab-cwd-row-arrow.txt" 2>&1 || fail "ArrowDown in the cwd field failed"
browser eval "$cwd_field_eval" --json > "$artifacts/ui-35-cwd-row-armed.json" 2>&1 || fail "could not read the armed row"
browser press Tab > "$artifacts/ui-tab-cwd-row.txt" 2>&1 || fail "Tab on a picked row failed"
browser wait 500 > /dev/null 2>&1 || true
browser eval "$cwd_field_eval" --json > "$artifacts/ui-36-cwd-row-taken.json" 2>&1 || fail "could not read the taken row"
browser click '#newSessionCloseBtn' > "$artifacts/ui-tab-cwd-close.txt" 2>&1 || true

# ============================ PHONE (COARSE POINTER) PHASE ============================
# A separate agent-browser session with Chromium's coarse-pointer Blink setting
# and the iPhone 15 Pro device descriptor; agent-browser's own stream server is
# required for the real CDP Input.dispatchTouchEvent phone tap.
phone_browser open "$app_url" > "$artifacts/phone-open.txt" 2>&1 || fail "phone browser could not open app"
phone_browser set device "iPhone 15 Pro" > "$artifacts/phone-device.json" 2>&1 || fail "phone browser could not set device"
phone_browser reload > "$artifacts/phone-reload.txt" 2>&1 || fail "phone browser reload failed"
phone_browser wait 1200 > /dev/null 2>&1 || true
phone_browser eval '(() => ({ innerWidth, innerHeight, devicePixelRatio, coarse: matchMedia("(pointer: coarse)").matches, hoverNone: matchMedia("(hover: none)").matches, hoverHover: matchMedia("(hover: hover)").matches }))()' --json > "$artifacts/phone-viewport.json" 2>&1 || fail "could not read phone viewport"
phone_browser fill '#pw' "$password" > "$artifacts/phone-login-fill.txt" 2>&1 || fail "phone login form did not render"
phone_browser click '#loginBtn' > "$artifacts/phone-login-click.txt" 2>&1 || fail "phone login button did not render"
phone_browser wait 3000 > /dev/null 2>&1 || true
phone_browser click '#toggleSidebarBtn' > "$artifacts/phone-open-sidebar.txt" 2>&1 || true
phone_browser wait 500 > /dev/null 2>&1 || true
phone_browser click "$card_selector" > "$artifacts/phone-select-session.txt" 2>&1 || fail "phone session card did not render"
phone_browser wait 1400 > /dev/null 2>&1 || true
if [[ "$(phone_evalv "document.body.classList.contains('sidebar-open')" 2>/dev/null || true)" == "True" ]]; then
  phone_browser click '#toggleSidebarBtn' > "$artifacts/phone-close-sidebar.txt" 2>&1 || true
  phone_browser wait 500 > /dev/null 2>&1 || true
fi
phone_browser focus '#msg' > "$artifacts/phone-focus-composer.txt" 2>&1 || fail "phone composer did not render"
phone_browser fill '#msg' '@' > "$artifacts/phone-type-at.txt" 2>&1 || fail "phone could not type @"
phone_wait_js "Boolean(document.querySelector('#msg') && document.querySelector('#msg').value === '@' && document.querySelectorAll('#modelPicker .pathPickerOption[data-picker-kind=\"peer\"]').length > 0 && getComputedStyle(document.querySelector('#modelPicker')).display !== 'none')" 80 || fail "phone peer rows did not appear"
sleep 0.5
capture_phone_picker ui-phone-01-open
phone_browser screenshot --full "$artifacts/ui-phone-01-open.png" > "$artifacts/ui-phone-01-open-screenshot.txt" 2>&1 || true

phone_browser fill '#msg' '@orion' > "$artifacts/phone-type-orion.txt" 2>&1 || fail "phone could not type @orion"
phone_wait_js "Boolean(document.querySelector('#msg') && document.querySelector('#msg').value === '@orion' && document.querySelectorAll('#modelPicker .pathPickerOption[data-picker-kind=\"peer\"]').length === 1 && getComputedStyle(document.querySelector('#modelPicker')).display !== 'none')" 80 || fail "phone orion peer row did not appear"
sleep 0.5
capture_phone_picker ui-phone-02-orion-before
phone_browser screenshot --full "$artifacts/ui-phone-02-orion-before.png" > "$artifacts/ui-phone-02-orion-before-screenshot.txt" 2>&1 || true
read -r phone_x phone_y < <(python3 - "$artifacts/ui-phone-02-orion-before.json" <<'PYPOINT'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
points = payload["data"]["result"].get("peerPoints") or []
if not points or not isinstance(points[0], dict):
    raise SystemExit("no phone peer point")
print(points[0]["x"], points[0]["y"])
PYPOINT
) || fail "could not compute phone peer option point"
touch_exit=0
node "$root/stream_touch.mjs" "$stream_port" "$phone_x" "$phone_y" > "$artifacts/ui-phone-touch-dispatch.json" 2>&1 || touch_exit=$?
sleep 0.9
touch_value="$(phone_evalv "document.querySelector('#msg').value" 2>/dev/null || true)"
if [[ "$touch_exit" -eq 0 && "$touch_value" == "@orion-peer" ]]; then
  touch_mode="cdp-touch"
else
  touch_mode="cdp-touch-failed"
fi
printf '%s\n' "$touch_mode" > "$artifacts/phone-touch-mode.txt"
printf '%s\n' "$touch_exit" > "$artifacts/phone-touch-exit.txt"
printf '%s\n' "$touch_value" > "$artifacts/phone-touch-value.txt"
sleep 0.4
capture_phone_picker ui-phone-03-after-touch
phone_browser screenshot --full "$artifacts/ui-phone-03-after-touch.png" > "$artifacts/ui-phone-03-after-touch-screenshot.txt" 2>&1 || true

# Full-ID rows on a phone: both duplicate peers must show the complete id and
# wrap within the viewport instead of clipping or widening the page.
phone_browser fill '#msg' '@twin' > "$artifacts/phone-type-twin.txt" 2>&1 || fail "phone could not type @twin"
phone_wait_js "Boolean(document.querySelector('#msg') && document.querySelector('#msg').value === '@twin' && document.querySelectorAll('#modelPicker .pathPickerOption[data-picker-kind=\"peer\"]').length === 2 && getComputedStyle(document.querySelector('#modelPicker')).display !== 'none')" 80 || fail "phone duplicate peer rows did not appear"
sleep 0.5
capture_phone_picker ui-phone-04-twin
phone_browser screenshot --full "$artifacts/ui-phone-04-twin.png" > "$artifacts/ui-phone-04-twin-screenshot.txt" 2>&1 || true
peer_received_phone_bytes="$(wc -c < "$home_dir/intercom-peer-received.jsonl" 2>/dev/null || echo 0)"
printf '%s\n' "${peer_received_phone_bytes//[[:space:]]/}" > "$artifacts/ui-phone-received-bytes.txt"
"${docker[@]}" exec "$container" sh -lc "f=\"\$HOME/.local/share/codoxear/send_journal/${session_id}.jsonl\"; if test -s \"\$f\"; then cat \"\$f\"; fi" > "$artifacts/journal-after-phone.jsonl" 2>/dev/null || true
phone_browser errors --json > "$artifacts/phone-browser-errors.json" 2>&1 || true
phone_browser console --json > "$artifacts/phone-browser-console.json" 2>&1 || true
phone_browser close > /dev/null 2>&1 || true

python3 - "$artifacts" <<'PY' > "$artifacts/phone-checks.json"
import json, sys
from pathlib import Path

artifacts = Path(sys.argv[1])
def result(name):
    try:
        payload = json.loads((artifacts / f"{name}.json").read_text(encoding="utf-8"))
        return payload.get("data", {}).get("result", {}) if isinstance(payload, dict) else {}
    except Exception as exc:
        return {"read_error": str(exc)}
def file_text(name, default=""):
    try: return (artifacts / name).read_text(encoding="utf-8").strip()
    except Exception: return default
def file_int(name):
    try: return int(file_text(name, "0") or "0")
    except Exception: return -1

registry = json.loads((artifacts / "intercom-peers.json").read_text(encoding="utf-8"))
registered = registry["peers"]
self_rows = [registered[key] for key in registry["order"] if key.startswith("self_")]
self_tokens = {row["id"] for row in self_rows if row.get("id")} | {row["name"] for row in self_rows if row.get("name")}
viewport_doc = result("phone-viewport")
phone_open = result("ui-phone-01-open")
phone_before = result("ui-phone-02-orion-before")
phone_after = result("ui-phone-03-after-touch")
phone_twin = result("ui-phone-04-twin")
touch_mode = file_text("phone-touch-mode.txt")
touch_exit = file_int("phone-touch-exit.txt")
touch_value = file_text("phone-touch-value.txt")
received_bytes = file_int("ui-phone-received-bytes.txt") if (artifacts / "ui-phone-received-bytes.txt").exists() else -1
journal = file_text("journal-after-phone.jsonl")

def provider_texts(state):
    return [str(row.get("text") or "") for row in state.get("providers", []) if isinstance(row, dict)]
def peer_text_blob(state):
    rows = state.get("peerOptions") or []
    return " ".join(str(row.get(key) or "") for row in rows if isinstance(row, dict) for key in ("text", "label", "title", "meta"))
def api_peer_rows():
    try:
        payload = json.loads((artifacts / "api-mention-targets-empty.json").read_text(encoding="utf-8"))
        return [row for row in payload.get("peers", []) if isinstance(row, dict)]
    except Exception:
        return []
def ui_peer_for(api_row, state):
    peer_id = api_row.get("id")
    name = api_row.get("name")
    for row in state.get("peerOptions") or []:
        if not isinstance(row, dict):
            continue
        blob = " ".join(str(row.get(key) or "") for key in ("text", "label", "title", "meta"))
        if peer_id and peer_id in blob:
            return row
        if name and name in blob and str(api_row.get("completion") or "") in blob:
            return row
    return None
def row_wraps(state, row):
    width = (state.get("viewport", {}) or {}).get("width", 0)
    return (
        isinstance(row, dict)
        and row.get("scrollWidth", 1) <= row.get("clientWidth", 0) + 1
        and str(row.get("whiteSpace") or "") != "nowrap"
        and all(rect["left"] >= -1 and rect["right"] <= width + 1 for rect in (state.get("peerRects") or []) if isinstance(rect, dict))
    )
def no_overflow(state):
    return (
        isinstance(state.get("overflow"), dict)
        and state["overflow"].get("document") is False
        and state["overflow"].get("picker") is False
        and isinstance(state.get("pickerRect"), dict)
        and state["pickerRect"]["left"] >= -1
        and state["pickerRect"]["right"] <= (state.get("viewport", {}) or {}).get("width", 0) + 1
        and all(isinstance(rect, dict) and rect["left"] >= -1 and rect["right"] <= (state.get("viewport", {}) or {}).get("width", 0) + 1 for rect in (state.get("peerRects") or []))
    )

checks = {
    "phone_viewport_coarse_pointer_no_hover": (
        viewport_doc.get("coarse") is True
        and viewport_doc.get("hoverNone") is True
        and viewport_doc.get("innerWidth") == 393
    ),
    "phone_device_descriptor_applied": (
        isinstance(phone_open.get("viewport"), dict)
        and phone_open["viewport"].get("width") == 393
        and 600 <= phone_open["viewport"].get("height", 0) <= 900
        and phone_open["viewport"].get("coarse") is True
        and phone_open["viewport"].get("hoverNone") is True
    ),
    "phone_mixed_rows_files_first_peer_group_after": (
        phone_open.get("pickerVisible") is True
        and bool(phone_open.get("peerOptions"))
        and bool(phone_open.get("pathOptions"))
        and "Intercom" in provider_texts(phone_open)
        and provider_texts(phone_open)[0] == phone_open.get("header")
        and provider_texts(phone_open)[0].startswith("/home/tester/path-completion-fixture")
        and provider_texts(phone_open)[-1] == "Intercom"
        and (phone_open.get("optionKinds") or []) == (["file"] * len(phone_open.get("pathOptions") or []) + ["peer"] * len(phone_open.get("peerOptions") or []))
    ),
    "phone_peer_rows_show_exact_completion_text": (
        bool(api_peer_rows())
        and all(ui_peer_for(row, phone_open) is not None and str(row.get("completion") or "") in str((ui_peer_for(row, phone_open) or {}).get("text") or "") for row in api_peer_rows())
    ),
    "phone_full_id_rows_wrap_within_viewport": (
        all(
            ui_peer_for(row, phone_open) is not None
            and row.get("completion") == row.get("id")
            and row["id"] in str((ui_peer_for(row, phone_open) or {}).get("text") or "")
            and row_wraps(phone_open, ui_peer_for(row, phone_open))
            for row in api_peer_rows() if row.get("completion_kind") == "id"
        )
        and phone_twin.get("value") == "@twin"
        and len(phone_twin.get("peerOptions") or []) == 2
        and all(
            ui_peer_for(api_row, phone_twin) is not None
            and row_wraps(phone_twin, ui_peer_for(api_row, phone_twin))
            and str(api_row.get("id") or "") in str((ui_peer_for(api_row, phone_twin) or {}).get("text") or "")
            for api_row in api_peer_rows() if api_row.get("name") and str(api_row["name"]).casefold() == "twin-agent" and api_row.get("id")
        )
        and no_overflow(phone_twin)
    ),
    "phone_self_peers_absent": (
        not any(token and token in peer_text_blob(phone_open) for token in self_tokens)
        and not any(token and token in peer_text_blob(phone_before) for token in self_tokens)
    ),
    "phone_no_viewport_overflow": no_overflow(phone_open) and no_overflow(phone_before) and no_overflow(phone_after),
    "phone_orion_row_ready": (
        len(phone_before.get("peerOptions") or []) == 1
        and "orion-peer" in str(phone_before["peerOptions"][0].get("label") or phone_before["peerOptions"][0].get("text") or "")
        and "Intercom" in str(phone_before["peerOptions"][0].get("meta") or phone_before["peerOptions"][0].get("text") or "")
    ),
    "phone_real_cdp_touch_dispatch": touch_mode == "cdp-touch" and touch_exit == 0,
    "phone_tap_inserts_exact_peer_without_sending": (
        touch_value == "@orion-peer"
        and phone_after.get("value") == "@orion-peer"
        and phone_after.get("pickerVisible") is False
    ),
    "phone_no_send_journal_or_intercom_delivery": (
        received_bytes == 0
        and "@orion-peer" not in journal
        and "@twin" not in journal
    ),
}
print(json.dumps({"checks": checks, "observed": {"viewport": viewport_doc, "open": phone_open, "orionBefore": phone_before, "afterTouch": phone_after, "twin": phone_twin, "touchMode": touch_mode, "touchExit": touch_exit, "touchValue": touch_value, "receivedBytes": received_bytes, "journal": journal}, "pass": all(checks.values())}, indent=2))
PY
python3 -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$artifacts/phone-checks.json" || fail "phone phase failed (real CDP touch is required); see $artifacts/phone-checks.json and $artifacts/ui-phone-touch-dispatch.json"

# ============================ BROKER OUTAGE PHASE ============================
broker_pid="$(tr -d '[:space:]' < "$home_dir/intercom-broker.pid" 2>/dev/null || true)"
if [[ ! "$broker_pid" =~ ^[0-9]+$ ]]; then
  fail "container intercom broker pid unavailable"
fi
printf '%s\n' "$broker_pid" > "$artifacts/intercom-broker-pid.txt"
"${docker[@]}" exec "$container" kill "$broker_pid" > "$artifacts/intercom-broker-kill.txt" 2>&1 || fail "could not stop container intercom broker"
outage_ready=0
outage_status=""
for _ in $(seq 1 80); do
  outage_status="$(api_complete_mention 'pln' "$artifacts/api-mention-outage.json" || true)"
  if [[ "$outage_status" == "200" ]] && python3 - "$artifacts/api-mention-outage.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1], encoding="utf-8")).get("peers_status") == "unavailable" else 1)
PY
  then
    outage_ready=1
    break
  fi
  sleep 0.25
done
[[ "$outage_ready" == 1 ]] || fail "intercom broker outage did not surface as peers_status unavailable; see $artifacts/api-mention-outage.json"
printf '%s\n' "$outage_status" > "$artifacts/api-mention-outage.status"
printf '%s\n' "$("${docker[@]}" exec "$container" sh -lc 'test -S "$HOME/.pi/agent/intercom/broker.sock" && echo socket-present || echo socket-absent' 2>/dev/null || true)" > "$artifacts/api-mention-outage-socket.txt"
printf '%s\n' "$(api_complete './pln' "$artifacts/api-outage-file-only.json")" > "$artifacts/api-outage-file-only.status"

# Desktop UI during the outage: file completion still renders and accepts,
# with a nonselectable Intercom-unavailable row and no toast/console noise.
browser errors --clear --json > "$artifacts/outage-errors-before.json" 2>&1 || true
browser console --clear --json > "$artifacts/outage-console-before.json" 2>&1 || true
browser fill '#msg' '@pln' > "$artifacts/ui-outage-prefix-source.txt" 2>&1 || fail "could not type @pln during outage"
wait_js "document.querySelector('#msg').value === '@pln' && Boolean(document.querySelector('#modelPicker .pathPickerOption:not([data-picker-kind=\"peer\"])')) && getComputedStyle(document.querySelector('#modelPicker')).display !== 'none'" 80 || fail "file completion did not render during intercom outage"
capture_picker ui-outage-01-prefix
browser eval '(() => { const t = document.querySelector("#toast"); if (!t) return { text: null, visible: false }; const cs = getComputedStyle(t); const r = t.getBoundingClientRect(); return { text: t.textContent, visible: cs.display !== "none" && cs.visibility !== "hidden" && r.width > 0 && r.height > 0 }; })()' --json > "$artifacts/ui-outage-toast.json" 2>&1 || fail "could not read toast during outage"
browser screenshot --full "$artifacts/ui-outage-01-prefix.png" > "$artifacts/ui-outage-01-prefix-screenshot.txt" 2>&1 || true
browser press Enter > "$artifacts/ui-outage-enter.txt" 2>&1 || fail "file acceptance failed during intercom outage"
wait_for_picker ui-outage-02-accepted 0.4
browser screenshot --full "$artifacts/ui-outage-02-accepted.png" > "$artifacts/ui-outage-02-accepted-screenshot.txt" 2>&1 || true
browser errors --json > "$artifacts/outage-browser-errors.json" 2>&1 || true
browser console --json > "$artifacts/outage-browser-console.json" 2>&1 || true

python3 - "$artifacts" <<'PY' > "$artifacts/outage-checks.json"
import json, sys
from pathlib import Path

artifacts = Path(sys.argv[1])
def body(name):
    try: return json.loads((artifacts / name).read_text(encoding="utf-8"))
    except Exception as exc: return {"read_error": str(exc)}
def result(name):
    try:
        payload = json.loads((artifacts / f"{name}.json").read_text(encoding="utf-8"))
        return payload.get("data", {}).get("result", {}) if isinstance(payload, dict) else {}
    except Exception as exc:
        return {"read_error": str(exc)}
def status(name):
    try: return (artifacts / name).read_text(encoding="utf-8").strip()
    except Exception as exc: return f"read_error: {exc}"
def provider_texts(state):
    return [str(row.get("text") or "") for row in state.get("providers", []) if isinstance(row, dict)]

outage = body("api-mention-outage.json")
file_only = body("api-outage-file-only.json")
prefix = result("ui-outage-01-prefix")
accepted = result("ui-outage-02-accepted")
toast = result("ui-outage-toast")
errors_doc = body("outage-browser-errors.json")
console_doc = body("outage-browser-console.json")
page_errors = errors_doc.get("data", {}).get("errors", errors_doc.get("errors", [])) if isinstance(errors_doc, dict) else ["unreadable"]
console_messages = console_doc.get("data", {}).get("messages", console_doc.get("messages", [])) if isinstance(console_doc, dict) else ["unreadable"]
status_rows = [row for row in prefix.get("statusRows", []) if isinstance(row, dict)]
status_row = status_rows[0] if len(status_rows) == 1 else None
nonselectable_status = (
    status_row is not None
    and str(status_row.get("text") or "").strip() == "Intercom unavailable"
    and (status_row.get("tagName") != "BUTTON" or status_row.get("disabled") is True)
    and "modelPickerOption" not in str(status_row.get("className") or "")
    and status_row.get("role") != "option"
    and not any(str(row.get("text") or "").strip() == "Intercom unavailable" for row in prefix.get("options", []) if isinstance(row, dict))
)
no_console_noise = all(
    str(message.get("type") or "").lower() not in {"error", "warning"}
    and not any(token in str(message.get("text") or "").lower() for token in ("intercom", "peers_status", "peer unavailable"))
    for message in console_messages if isinstance(message, dict)
) and not any(not isinstance(message, dict) for message in console_messages)
checks = {
    "outage_mention_keeps_files_and_reports_unavailable": (
        status("api-mention-outage.status") == "200"
        and outage.get("ok") is True
        and outage.get("peers") == []
        and outage.get("peers_status") == "unavailable"
        and outage.get("peers_truncated") is False
        and any(entry.get("name") == "plain.txt" for entry in outage.get("entries", []) if isinstance(entry, dict))
    ),
    "outage_file_only_unchanged": (
        status("api-outage-file-only.status") == "200"
        and file_only.get("ok") is True
        and not any(key in file_only for key in ("peers", "peers_status", "peers_truncated"))
        and any(entry.get("name") == "plain.txt" for entry in file_only.get("entries", []) if isinstance(entry, dict))
    ),
    "outage_ui_shows_file_completion_with_peer_status_row": (
        prefix.get("pickerVisible") is True
        and prefix.get("value") == "@pln"
        and not prefix.get("peerOptions")
        and [row.get("text") for row in prefix.get("pathOptions", [])] == ["plain.txt"]
        and provider_texts(prefix)[0] == "/home/tester/path-completion-fixture"
        and prefix.get("header") == "/home/tester/path-completion-fixture"
        and (prefix.get("optionKinds") or ["peer"])[0] != "peer"
        and isinstance(prefix.get("ariaLabel"), str) and prefix.get("ariaLabel") != "Available paths"
    ),
    "outage_ui_status_row_is_nonselectable_intercom_unavailable": nonselectable_status,
    "outage_ui_enter_accepts_file": (
        accepted.get("value") == "@plain.txt" and accepted.get("pickerVisible") is False
    ),
    "outage_ui_no_toast_or_console_noise": (
        not (toast.get("visible") if isinstance(toast, dict) else False)
        and not str((toast.get("text") if isinstance(toast, dict) else "") or "").strip()
        and isinstance(errors_doc, dict) and "read_error" not in errors_doc
        and isinstance(console_doc, dict) and "read_error" not in console_doc
        and page_errors == []
        and no_console_noise
    ),
}
print(json.dumps({"checks": checks, "observed": {"outage": outage, "fileOnly": file_only, "prefix": prefix, "accepted": accepted, "toast": toast, "pageErrors": page_errors, "consoleMessages": console_messages, "socket": (artifacts / "api-mention-outage-socket.txt").read_text().strip() if (artifacts / "api-mention-outage-socket.txt").exists() else None}, "pass": all(checks.values())}, indent=2))
PY
python3 -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$artifacts/outage-checks.json" || fail "broker outage phase failed; see $artifacts/outage-checks.json"

browser errors --json > "$artifacts/browser-errors.json" 2>&1 || true
browser console --json > "$artifacts/browser-console.json" 2>&1 || true

python3 - "$artifacts" <<'PY' > "$artifacts/ui-checks.json"
import json, sys
from pathlib import Path

artifacts = Path(sys.argv[1])
def result(name):
    try:
        payload = json.loads((artifacts / f"{name}.json").read_text(encoding="utf-8"))
        return payload.get("data", {}).get("result", {}) if isinstance(payload, dict) else {}
    except Exception as exc:
        return {"read_error": str(exc)}
def load(name):
    try: return json.loads((artifacts / name).read_text(encoding="utf-8"))
    except Exception as exc: return {"read_error": str(exc)}
def file_text(name, default=""):
    try: return (artifacts / name).read_text(encoding="utf-8").strip()
    except Exception: return default
def file_int(name):
    try: return int(file_text(name, "0") or "0")
    except Exception: return -1
def texts(state): return [row.get("text") for row in state.get("pathOptions", []) if isinstance(row, dict)]
def active(state): return next((row.get("text") for row in state.get("pathOptions", []) if isinstance(row, dict) and row.get("active")), None)
def peer_options(state): return [row for row in state.get("peerOptions", []) if isinstance(row, dict)]
def provider_texts(state): return [str(row.get("text") or "") for row in state.get("providers", []) if isinstance(row, dict)]
def peer_blob(state):
    return " ".join(str(row.get(key) or "") for row in peer_options(state) for key in ("text", "label", "title", "meta"))
def mention_aria(state):
    label = state.get("ariaLabel")
    return isinstance(label, str) and bool(label.strip()) and label != "Available paths" and any(token in label.lower() for token in ("intercom", "mention", "peer"))
def file_only_ui(state):
    return (
        state.get("ariaLabel") == "Available paths"
        and not peer_options(state)
        and not any("intercom" in text.lower() for text in provider_texts(state))
    )

registry = json.loads((artifacts / "intercom-peers.json").read_text(encoding="utf-8"))
registered = registry["peers"]
self_rows = [registered[key] for key in registry["order"] if key.startswith("self_")]
self_tokens = {row["id"] for row in self_rows if row.get("id")} | {row["name"] for row in self_rows if row.get("name")}
api_twin_peers = (load("api-mention-twin.json").get("peers") or []) if isinstance(load("api-mention-twin.json"), dict) else []
twin_expected_first = api_twin_peers[0]["id"] if len(api_twin_peers) > 0 and isinstance(api_twin_peers[0], dict) else None
twin_expected_second = api_twin_peers[1]["id"] if len(api_twin_peers) > 1 and isinstance(api_twin_peers[1], dict) else None
api_empty_peers = (load("api-mention-targets-empty.json").get("peers") or []) if isinstance(load("api-mention-targets-empty.json"), dict) else []

def ui_peer_for(api_row, state):
    rows = peer_options(state)
    peer_id = api_row.get("id")
    name = api_row.get("name")
    for row in rows:
        blob = " ".join(str(row.get(key) or "") for key in ("text", "label", "title", "meta"))
        if peer_id and peer_id in blob:
            return row
        if name and name in blob and str(api_row.get("completion") or "") in blob:
            return row
    return None

def peer_visible_completions(state):
    result_rows = {}
    for api_row in api_empty_peers:
        if not isinstance(api_row, dict):
            continue
        found = ui_peer_for(api_row, state)
        result_rows[api_row.get("id")] = bool(found) and str(api_row.get("completion") or "") in str(found.get("text") or "")
    return result_rows

def peer_kinds_first(state):
    kinds = state.get("optionKinds") or []
    files_count = len(state.get("pathOptions") or [])
    peers_count = len(state.get("peerOptions") or [])
    return kinds == (["file"] * files_count + ["peer"] * peers_count)

first = result("ui-01-dot-slash")
fragment = result("ui-02-fragment")
subdir_active = result("ui-04-subdir-active")
subdir = result("ui-05-subdir-children")
file_accepted = result("ui-06-file-accepted")
draft_reload = result("ui-07-path-draft-reloaded")
space_option = result("ui-08-spacey-option")
space_children = result("ui-09-spacey-children")
index_zero = result("ui-10-index-zero-slash")
absolute = result("ui-11-mid-message-absolute")
url = result("ui-12-url-nontrigger")
before_escape = result("ui-13-before-escape")
after_escape = result("ui-14-after-escape")
reopened = result("ui-15-reopened")
before_caret = result("ui-16-before-caret-click")
after_caret = result("ui-17-after-caret-click")
mention_open = result("ui-18-mention-open")
mention_fragment = result("ui-19-mention-fragment")
mention_accepted = result("ui-20-mention-accepted")
mention_email = result("ui-21-mention-email")
mention_nomatch = result("ui-22-mention-nomatch")
mention_enter = result("ui-23-mention-enter")
mention_link = result("ui-24-mention-link")
mention_viewer = result("ui-25-mention-viewer")
picker_immediate = result("ui-37-picker-immediate")
cwd_immediate = result("ui-38-cwd-immediate")
cwd_singleton = result("ui-39-cwd-singleton")
cwd_arrow_cold = result("ui-41-cwd-arrow-cold")
cwd_top_row = result("ui-43-cwd-top-row")
cwd_second_tab = result("ui-44-cwd-second-tab")
cwd_noise = result("ui-45-cwd-noise")
cwd_arrow_warm = result("ui-42-cwd-arrow-warm")
cwd_late = result("ui-40-cwd-late")
picker_typed = result("ui-26-picker-typed")
picker_complete = result("ui-27-picker-complete")
picker_file = result("ui-28-picker-file")
picker_opened = result("ui-29-picker-opened")
picker_nomatch = result("ui-30-picker-nomatch")
cwd_typed = result("ui-31-cwd-typed")
cwd_complete = result("ui-32-cwd-complete")
cwd_shared = result("ui-33-cwd-shared")
cwd_shift = result("ui-34-cwd-shift")
cwd_row_armed = result("ui-35-cwd-row-armed")
cwd_row_taken = result("ui-36-cwd-row-taken")
peer_prefix_parent = result("ui-peer-prefix-parent")
peer_prefix_home = result("ui-peer-prefix-home")
peer_enter_before = result("ui-peer-enter-before")
peer_enter_after = result("ui-peer-enter-after")
peer_pointer_before = result("ui-peer-pointer-before")
peer_pointer_after = result("ui-peer-pointer-after")
peer_twin_before = result("ui-peer-twin-before")
peer_twin_enter = result("ui-peer-twin-enter")
peer_twin_pointer_before = result("ui-peer-twin-pointer-before")
peer_twin_pointer_after = result("ui-peer-twin-pointer-after")
peer_self = result("ui-peer-self")
peer_homonym = result("ui-peer-homonym")
peer_dir_before = result("ui-peer-dir-before")
peer_dir_after = result("ui-peer-dir-after")
peer_dom_before = result("ui-peer-dom-before")
peer_dom_after = result("ui-peer-dom-after")
messages_before = load("messages-before-peer-ui.json")
messages_after = load("messages-after-peer-ui.json")
peer_journal_bytes = file_int("ui-peer-send-journal-bytes.txt")
peer_received_bytes = file_int("ui-peer-received-bytes.txt")

checks = {
    "dot_slash_opens_fixture_picker": first.get("pickerVisible") is True and first.get("ariaLabel") == "Available paths" and first.get("header") == "/home/tester/path-completion-fixture" and {"my dir/", "subdir/", "plain.txt"}.issubset(set(texts(first))) and not peer_options(first),
    "dot_slash_hides_dotfile": ".hidden" not in texts(first),
    "fragment_narrows_to_plain_file": fragment.get("value") == "./pln" and texts(fragment) == ["plain.txt"],
    "arrow_selects_subdir": active(subdir_active) == "subdir/",
    "tab_drills_subdir": subdir.get("value") == "./subdir/" and subdir.get("pickerVisible") is True and subdir.get("header") == "/home/tester/path-completion-fixture/subdir" and texts(subdir) == ["child.txt"],
    "enter_accepts_file_and_closes": file_accepted.get("value") == "./subdir/child.txt" and file_accepted.get("pickerVisible") is False,
    "accepted_path_survives_reload": draft_reload.get("value") == "./subdir/child.txt",
    "spacey_directory_option": space_option.get("value") == "./my" and texts(space_option) == ["my dir/"],
    "spacey_directory_drills": space_children.get("value") == "./my dir/" and space_children.get("pickerVisible") is True and space_children.get("header") == "/home/tester/path-completion-fixture/my dir" and texts(space_children) == ["space-child.txt"],
    "index_zero_slash_is_command_picker": index_zero.get("value") == "/" and index_zero.get("pickerVisible") is True and index_zero.get("ariaLabel") == "Available commands" and not index_zero.get("pathOptions"),
    "mid_message_slash_is_absolute_picker": absolute.get("value") == " /e" and absolute.get("pickerVisible") is True and absolute.get("ariaLabel") == "Available paths" and absolute.get("header") == "/" and "etc/" in texts(absolute) and not peer_options(absolute),
    "url_never_opens_path_picker": url.get("value") == "https://example.com" and not url.get("pickerVisible") and not url.get("pathOptions"),
    "escape_closes_path_picker": before_escape.get("pickerVisible") is True and after_escape.get("pickerVisible") is False,
    "next_input_reopens_path_picker": reopened.get("value") == "./p" and reopened.get("pickerVisible") is True and reopened.get("ariaLabel") == "Available paths",
    "caret_click_leaves_token_and_closes": before_caret.get("pickerVisible") is True and after_caret.get("pickerVisible") is False and isinstance(after_caret.get("caret"), int) and after_caret["caret"] <= 1,
    "mention_opens_picker_at_cwd": (
        mention_open.get("value") == "@"
        and mention_open.get("pickerVisible") is True
        and mention_aria(mention_open)
        and mention_open.get("header") == "/home/tester/path-completion-fixture"
        and {"subdir/", "plain.txt"}.issubset(set(texts(mention_open)))
        and bool(peer_options(mention_open))
        and "Intercom" in provider_texts(mention_open)
        and provider_texts(mention_open)[0] == "/home/tester/path-completion-fixture"
        and provider_texts(mention_open)[-1] == "Intercom"
        and peer_kinds_first(mention_open)
        and not any(token and token in peer_blob(mention_open) for token in self_tokens)
    ),
    "mention_fragment_narrows": (
        mention_fragment.get("value") == "@pln"
        and texts(mention_fragment) == ["plain.txt"]
        and any("plain.txt" in str(row.get("text") or "") for row in peer_options(mention_fragment))
        and "Intercom" in provider_texts(mention_fragment)
        and provider_texts(mention_fragment)[0] == "/home/tester/path-completion-fixture"
        and provider_texts(mention_fragment)[-1] == "Intercom"
        and peer_kinds_first(mention_fragment)
    ),
    "peer_rows_show_exact_completion_text": (
        bool(api_empty_peers)
        and all(peer_visible_completions(mention_open).values())
    ),
    "id_completion_rows_show_full_id": (
        bool(api_empty_peers)
        and sum(1 for row in api_empty_peers if isinstance(row, dict) and row.get("completion_kind") == "id") >= 4
        and all(
            row.get("completion") == row.get("id")
            and row.get("id") in str((ui_peer_for(row, mention_open) or {}).get("text") or "")
            for row in api_empty_peers if isinstance(row, dict) and row.get("completion_kind") == "id"
        )
    ),
    "mention_accept_keeps_marker": mention_accepted.get("value") == "@plain.txt" and mention_accepted.get("pickerVisible") is False,
    "mention_email_never_triggers": mention_email.get("value") == "foo@bar" and not mention_email.get("pickerVisible") and not mention_email.get("pathOptions") and not peer_options(mention_email),
    "mention_no_match_does_not_swallow_enter": mention_nomatch.get("pickerVisible") is True and str(mention_enter.get("value", "")).endswith("\n"),
    "mention_message_renders_a_link": mention_link.get("text") == "@plain.txt" and mention_link.get("kind") == "text" and str(mention_link.get("path", "")).endswith("/plain.txt") and not mention_link.get("pendingLink"),
    "mention_link_opens_the_file": mention_viewer.get("viewerDisplay") not in {None, "none"} and str(mention_viewer.get("path", "")).endswith("plain.txt"),
    "path_prefixes_stay_file_only": (
        file_only_ui(peer_prefix_parent) and peer_prefix_parent.get("value") == "../" and peer_prefix_parent.get("pickerVisible") is True
        and bool(texts(peer_prefix_parent))
        and file_only_ui(peer_prefix_home) and peer_prefix_home.get("value") == "~/" and peer_prefix_home.get("pickerVisible") is True
        and bool(texts(peer_prefix_home))
        and file_only_ui(first) and file_only_ui(absolute)
    ),
    "peer_enter_inserts_unique_name_without_sending": (
        peer_enter_before.get("value") == "@orion"
        and len(peer_options(peer_enter_before)) == 1
        and "orion-peer" in peer_blob(peer_enter_before)
        and peer_enter_after.get("value") == "@orion-peer"
        and peer_enter_after.get("pickerVisible") is False
        and peer_enter_after.get("caret") == len("@orion-peer")
    ),
    "peer_pointer_inserts_unique_name_without_sending": (
        peer_pointer_before.get("value") == "@oar"
        and len(peer_options(peer_pointer_before)) == 1
        and "oar-partner" in peer_blob(peer_pointer_before)
        and peer_pointer_after.get("value") == "@oar-partner"
        and peer_pointer_after.get("pickerVisible") is False
    ),
    "duplicate_peer_pair_enter_inserts_first_full_id": (
        peer_twin_before.get("value") == "@twin"
        and len(peer_options(peer_twin_before)) == 2
        and isinstance(twin_expected_first, str)
        and peer_twin_enter.get("value") == "@" + twin_expected_first
        and peer_twin_enter.get("pickerVisible") is False
    ),
    "duplicate_peer_pair_pointer_inserts_second_full_id": (
        peer_twin_pointer_before.get("value") == "@twin"
        and len(peer_options(peer_twin_pointer_before)) == 2
        and isinstance(twin_expected_second, str)
        and peer_twin_pointer_after.get("value") == "@" + twin_expected_second
        and peer_twin_pointer_after.get("pickerVisible") is False
    ),
    "self_peers_never_enter_the_menu": (
        not peer_options(peer_self)
        and not any(token and token in peer_blob(peer_self) for token in self_tokens)
    ),
    "peer_file_homonym_rows_are_separate_groups": (
        peer_homonym.get("value") == "@plain"
        and len(peer_options(peer_homonym)) == 1
        and "plain.txt" in peer_blob(peer_homonym)
        and texts(peer_homonym) == ["plain.txt"]
        and "Intercom" in provider_texts(peer_homonym)
        and provider_texts(peer_homonym)[0] == "/home/tester/path-completion-fixture"
        and provider_texts(peer_homonym)[-1] == "Intercom"
        and peer_kinds_first(peer_homonym)
    ),
    "directory_homonym_takes_default_enter": (
        peer_dir_before.get("value") == "@sub"
        and bool(peer_options(peer_dir_before))
        and "Intercom" in provider_texts(peer_dir_before)
        and provider_texts(peer_dir_before)[0] == "/home/tester/path-completion-fixture"
        and provider_texts(peer_dir_before)[-1] == "Intercom"
        and (peer_dir_before.get("optionKinds") or ["peer"])[0] != "peer"
        and peer_kinds_first(peer_dir_before)
        and peer_dir_after.get("value") == "@subdir/"
        and peer_dir_after.get("pickerVisible") is True
        and peer_dir_after.get("header") == "/home/tester/path-completion-fixture/subdir"
        and texts(peer_dir_after) == ["child.txt"]
    ),
    "peer_selection_never_sends_or_delivers": (
        isinstance(peer_dom_before, dict) and isinstance(peer_dom_after, dict)
        and peer_dom_before.get("userRows") == peer_dom_after.get("userRows")
        and peer_dom_before.get("pendingRows") == peer_dom_after.get("pendingRows")
        and isinstance(messages_before, dict) and isinstance(messages_after, dict)
        and isinstance(messages_before.get("events"), list) and messages_before.get("events") == messages_after.get("events")
        and not any("@orion-peer" in str(event.get("text") or "") or "@oar-partner" in str(event.get("text") or "") or "@twin" in str(event.get("text") or "") for event in messages_before.get("events", []) if isinstance(event, dict))
        and peer_journal_bytes == 0
        and peer_received_bytes == 0
    ),
    # Path *fields*: Tab completes from the listing prefetched while typing, keeps
    # focus, drills into a completed directory, takes a row the arrows picked, and
    # stays native when there is nothing to complete (Shift+Tab always native).
    # Typing and pressing Tab immediately is the gesture a person makes; its
    # outcome must not depend on a fetch having landed first.
    "tab_immediate_picker_completes": picker_immediate.get("value") == "my dir" and picker_immediate.get("focused") is True,
    "tab_immediate_cwd_completes": cwd_immediate.get("value") == "/home/tester/tab-cwd-fixture/beta" and cwd_immediate.get("focused") is True,
    "tab_completes_picker_directory": picker_typed.get("value") == "subd" and picker_complete.get("value") == "subdir" and picker_complete.get("focused") is True,
    "tab_picker_drill_lists_children": any("child.txt" in str(row) for row in picker_complete.get("rows") or []),
    "tab_completes_picker_file": picker_file.get("value") == "plain.txt" and picker_file.get("focused") is True,
    "tab_completed_file_opens": picker_opened.get("viewer") not in {None, "none"} and str(picker_opened.get("path", "")).endswith("plain.txt"),
    "tab_without_completion_moves_focus": picker_nomatch.get("focused") is False and picker_nomatch.get("menuOpen") is False,
    "tab_completes_cwd_directory": cwd_typed.get("value") == "/home/tester/tab-cwd-fixture/alph" and cwd_complete.get("value") == "/home/tester/tab-cwd-fixture/alpha" and cwd_complete.get("focused") is True,
    # Completing a name does not drill: the next Tab leaves the field.
    "tab_completes_then_escapes": cwd_second_tab.get("value") == "/home/tester/tab-cwd-fixture/alpha" and cwd_second_tab.get("activeId") == "newSessionNameInput",
    "tab_never_suggests_artifact_directories": bool(cwd_noise.get("rows")) and not any("__pycache__" in str(row) for row in cwd_noise.get("rows") or []),
    # Cold and warm must not differ: the picked row wins in both.
    "tab_takes_the_top_listed_row": cwd_top_row.get("value") == "/home/tester/tab-cwd-fixture/alpha" and cwd_top_row.get("focused") is True,
    "tab_arrow_cold_matches_warm": cwd_arrow_cold.get("value") == cwd_arrow_warm.get("value") == "/home/tester/tab-cwd-fixture/alpha" and cwd_arrow_cold.get("focused") is True and cwd_arrow_warm.get("focused") is True,
    "tab_cwd_single_entry_directory": cwd_singleton.get("value") == "/home/tester/tab-cwd-fixture/alpha/inner" and cwd_singleton.get("focused") is True,
    "late_decision_does_not_steal_focus": cwd_late.get("activeId") == "newSessionModelInput",
    "tab_cwd_shared_prefix": cwd_shared.get("value") == "/home/tester/tab-cwd-fixture/alp",
    "shift_tab_never_completes": cwd_shift.get("value") == "/home/tester/tab-cwd-fixture/alph" and cwd_shift.get("focused") is False,
    "tab_takes_the_picked_row": bool(cwd_row_armed.get("activeRow")) and cwd_row_taken.get("value") == cwd_row_armed.get("activeRow") and cwd_row_taken.get("focused") is True,
}
print(json.dumps({"checks": checks, "observed": {"dot_slash": first, "fragment": fragment, "subdir_active": subdir_active, "subdir": subdir, "file_accepted": file_accepted, "draft_reload": draft_reload, "space_option": space_option, "space_children": space_children, "index_zero": index_zero, "absolute": absolute, "url": url, "before_escape": before_escape, "after_escape": after_escape, "reopened": reopened, "before_caret": before_caret, "after_caret": after_caret, "mention_open": mention_open, "mention_fragment": mention_fragment, "mention_accepted": mention_accepted, "mention_email": mention_email, "mention_nomatch": mention_nomatch, "mention_enter": mention_enter, "mention_link": mention_link, "mention_viewer": mention_viewer, "peer_prefix_parent": peer_prefix_parent, "peer_prefix_home": peer_prefix_home, "peer_enter_before": peer_enter_before, "peer_enter_after": peer_enter_after, "peer_pointer_before": peer_pointer_before, "peer_pointer_after": peer_pointer_after, "peer_twin_before": peer_twin_before, "peer_twin_enter": peer_twin_enter, "peer_twin_pointer_before": peer_twin_pointer_before, "peer_twin_pointer_after": peer_twin_pointer_after, "peer_self": peer_self, "peer_homonym": peer_homonym, "peer_dir_before": peer_dir_before, "peer_dir_after": peer_dir_after, "peer_dom_before": peer_dom_before, "peer_dom_after": peer_dom_after, "peer_journal_bytes": peer_journal_bytes, "peer_received_bytes": peer_received_bytes, "picker_typed": picker_typed, "picker_complete": picker_complete, "picker_file": picker_file, "picker_opened": picker_opened, "picker_nomatch": picker_nomatch, "cwd_typed": cwd_typed, "cwd_complete": cwd_complete, "cwd_shared": cwd_shared, "cwd_shift": cwd_shift, "cwd_row_armed": cwd_row_armed, "cwd_row_taken": cwd_row_taken, "picker_immediate": picker_immediate, "cwd_immediate": cwd_immediate, "cwd_singleton": cwd_singleton, "cwd_arrow_cold": cwd_arrow_cold, "cwd_top_row": cwd_top_row, "cwd_second_tab": cwd_second_tab, "cwd_noise": cwd_noise, "cwd_arrow_warm": cwd_arrow_warm, "cwd_late": cwd_late}, "pass": all(checks.values())}, indent=2))
PY

python3 - "$artifacts" "$target_commit" <<'PY' > "$artifacts/report.json"
import json, sys
from pathlib import Path
artifacts = Path(sys.argv[1])
api = json.loads((artifacts / "api-checks.json").read_text(encoding="utf-8"))
ui = json.loads((artifacts / "ui-checks.json").read_text(encoding="utf-8"))
phone = json.loads((artifacts / "phone-checks.json").read_text(encoding="utf-8"))
outage = json.loads((artifacts / "outage-checks.json").read_text(encoding="utf-8"))
print(json.dumps({"commit": sys.argv[2], "api": api, "ui": ui, "phone": phone, "outage": outage,
                  "pass": api["pass"] and ui["pass"] and phone["pass"] and outage["pass"]}, indent=2))
PY

cat "$artifacts/api-checks.json"
cat "$artifacts/ui-checks.json"
cat "$artifacts/phone-checks.json"
cat "$artifacts/outage-checks.json"
if ! python3 -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$artifacts/report.json"; then
  echo "FAIL: path-completion verification failed; artifacts=$artifacts" >&2
  exit 1
fi
printf 'PASS: path completion verified (composer picker + intercom mention peers + path-field Tab + coarse-pointer phone) at %s; artifacts=%s screenshots=%s\n' "$short_commit" "$artifacts" "$artifacts/ui-01-dot-slash.png,$artifacts/ui-05-subdir-children.png,$artifacts/ui-09-spacey-children.png,$artifacts/ui-11-mid-message-absolute.png,$artifacts/ui-17-after-caret-click.png,$artifacts/ui-18-mention-open.png,$artifacts/ui-20-mention-accepted.png,$artifacts/ui-24-mention-link.png,$artifacts/ui-25-mention-viewer.png,$artifacts/ui-peer-enter-before.png,$artifacts/ui-peer-homonym.png,$artifacts/ui-phone-01-open.png,$artifacts/ui-phone-02-orion-before.png,$artifacts/ui-phone-03-after-touch.png,$artifacts/ui-outage-01-prefix.png,$artifacts/ui-27-picker-complete.png,$artifacts/ui-32-cwd-complete.png"
