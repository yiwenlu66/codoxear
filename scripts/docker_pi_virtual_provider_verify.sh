#!/usr/bin/env bash
# Docker-isolated behavioral verifier for Pi's runtime model registry: a
# synthetic agent dir declares one physical provider in models.json and one
# extension registers a virtual provider, so every catalog surface separates
# what only a running Pi can enumerate from what a static file can project.
#
# Proves, against a real server/broker/browser built from the requested commit:
#   A  the server's launch catalog is Pi's runtime registry (virtual provider,
#      models.json provider, per-model thinking levels) reached by polling,
#   A2 a cold start whose probe outlasts the cold-wait budget serves the static
#      projection first and the registry on a later poll,
#   B  removing the extension from the agent dir removes the provider (after a
#      container restart, and — since the fingerprint covers the extensions
#      tree — observed live as well),
#   C  the New session dialog's browse list carries the virtual models under a
#      provider group and still lists the models.json model,
#   D  the composer's /model picker lists `provider/id` pairs and narrows them,
#   E  a web launch on `virtual-test/demo-sol` hands Pi a virtual provider/model
#      and the session binds (its first turn is expected to fail).
#
# The application is built from a Git archive of the requested commit (plus a
# regenerated browser bundle) and runs under a container-only HOME. The host
# browser may connect only to a loopback port other than 8743; no host Codoxear
# runtime, deployment state, or real Pi config is mounted or copied.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/docker_pi_virtual_provider_verify.sh [commit]

Writes report.json, browser probes, screenshots, and diagnostics to a new
/tmp/codoxear-pi-virtual-verify.* directory.

Environment:
  CODOXEAR_PI_VIRTUAL_PORT      Loopback port (default: 19679; never 8743)
  CODOXEAR_PI_VIRTUAL_IMAGE     Image tag (default: codoxear-pi-virtual:<commit>)
  CODOXEAR_PI_VIRTUAL_PASSWORD  Login password (default: docker-pi-virtual-password)
  CODOXEAR_PI_VIRTUAL_TIMEOUT   Seconds to wait for the registry per phase (default: 60)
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
port="${CODOXEAR_PI_VIRTUAL_PORT:-19679}"
password="${CODOXEAR_PI_VIRTUAL_PASSWORD:-docker-pi-virtual-password}"
image="${CODOXEAR_PI_VIRTUAL_IMAGE:-codoxear-pi-virtual:${short_commit}}"
registry_timeout="${CODOXEAR_PI_VIRTUAL_TIMEOUT:-60}"
container="codoxear-pi-virtual-${short_commit}-${port}"
root="$(mktemp -d /tmp/codoxear-pi-virtual-build.XXXXXX)"
artifacts="$(mktemp -d /tmp/codoxear-pi-virtual-verify.XXXXXX)"
home_dir="$root/home"
browser_session="codoxear-pi-virtual-${short_commit}-$$"
readonly root artifacts home_dir browser_session
readonly -a docker=(sudo docker)

if [[ "$port" == "8743" ]]; then echo "refusing live Codoxear port 8743" >&2; exit 2; fi
if [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || ((port > 65535)); then echo "invalid loopback port: $port" >&2; exit 2; fi
if [[ ! "$registry_timeout" =~ ^[1-9][0-9]{0,3}$ ]]; then echo "invalid registry timeout: $registry_timeout" >&2; exit 2; fi
if [[ -n "${CODEXEAR_APP_DIR:-}${CODEX_WEB_APP_DIR:-}" ]]; then echo "refusing host app-dir override" >&2; exit 2; fi
command -v agent-browser >/dev/null || { echo "agent-browser is required" >&2; exit 2; }
command -v npx >/dev/null || { echo "npx is required (bundle rebuild)" >&2; exit 2; }

browser() { AGENT_BROWSER_SESSION="$browser_session" agent-browser "$@"; }
capture_container_diagnostics() {
  "${docker[@]}" logs "$container" > "$artifacts/server.log" 2>&1 || true
  "${docker[@]}" exec "$container" sh -lc '
    printf "HOME=%s\n" "$HOME"
    python3 -c "from codoxear.util import default_app_dir; print(default_app_dir())" 2>&1 || true
    printf "%s\n" "--- extensions ---"
    ls -l "$HOME/.pi/agent/extensions" 2>&1 || true
    printf "%s\n" "--- sidecars ---"
    for meta in "$HOME"/.local/share/codoxear/socks/*.json; do
      test -f "$meta" || continue
      printf "SIDECAR %s\n" "$meta"
      cat "$meta"
      printf "\n"
    done 2>/dev/null || true
    printf "%s\n" "--- pi session logs ---"
    for log in "$HOME"/.pi/agent/sessions/*/*.jsonl; do
      test -f "$log" || continue
      printf "PI_LOG %s\n" "$log"
      grep -h "model_change" "$log" 2>/dev/null | head -3 || true
    done 2>/dev/null || true
    printf "%s\n" "--- launches ---"
    cat "$HOME"/.local/share/codoxear/session_launches.jsonl 2>/dev/null || true
    printf "%s\n" "--- bootstrap log ---"
    tail -20 "$HOME/pi-bootstrap.log" 2>/dev/null || true
    printf "%s\n" "--- sessiond log ---"
    tail -40 "$HOME/sessiond.log" 2>/dev/null || true
  ' > "$artifacts/launch-records.txt" 2>&1 || true
}
cleanup() {
  browser close >/dev/null 2>&1 || true
  "${docker[@]}" rm -f "$container" >/dev/null 2>&1 || true
  /bin/rm -rf "$root"
}
trap cleanup EXIT
fail() { echo "FAIL: $*" >&2; capture_container_diagnostics; exit 1; }

# ---------------------------------------------------------------- synthetic Pi
# One physical provider (models.json, distinguishable from the registry), one
# virtual provider registered by an extension at extension load, and no
# auth.json / trust.json / host config: the virtual provider needs no
# credentials by construction, which is itself part of what is proven.
write_pi_fixture() {
  local agent_dir="$home_dir/.pi/agent"
  umask 022
  mkdir -p "$agent_dir/extensions" "$home_dir/.local/share"
  cat > "$agent_dir/extensions/virtual-test.ts" <<'TS'
export default function (pi) {
  for (const id of ["demo-sol", "demo-luna"]) {
    pi.registerVirtualModel({
      provider: "virtual-test",
      id,
      name: `Demo ${id}`,
      contextWindow: 424242,
      maxTokens: 12345,
      thinkingLevels: ["minimal", "xhigh", "max"],
      route() { throw new Error("verification fixture: no route"); },
    });
  }
}
TS
  cat > "$agent_dir/models.json" <<'JSON'
{"providers": {"fixture-provider": {"baseUrl": "http://127.0.0.1:9/v1", "apiKey": "fixture-key", "api": "openai-completions", "models": [{"id": "fixture-model", "contextWindow": 131072, "maxTokens": 8192, "reasoning": false}]}}}
JSON
  cat > "$agent_dir/settings.json" <<'JSON'
{"defaultProvider": "fixture-provider", "defaultModel": "fixture-model", "defaultThinkingLevel": "high"}
JSON
  chmod -R a+rX "$home_dir"
}

# Verification fixture only: an extension that delays its own load past
# codoxear's cold-wait budget, so a cold server provably serves the static
# projection first and the registry on a later poll. Installed for one phase.
write_slow_load_fixture() {
  cat > "$home_dir/.pi/agent/extensions/zz-slow-load.ts" <<'TS'
await new Promise((resolve) => setTimeout(resolve, 2600));
export default function () {}
TS
  chmod a+r "$home_dir/.pi/agent/extensions/zz-slow-load.ts"
}

# Container entrypoint: re-run by `docker restart`, so it must be idempotent.
write_entrypoint() {
  cat > "$home_dir/entrypoint.sh" <<'ENTRY'
set -eu
cd /workspace
export PYTHONPATH=/workspace
sock_dir="$HOME/.local/share/codoxear/socks"
mkdir -p "$sock_dir"
# No broker of this incarnation exists yet, so every socket file here names a
# process that died with the previous incarnation.
/bin/rm -f "$sock_dir"/*.sock "$sock_dir"/*.json 2>/dev/null || true
seed_id=docker-pi-virtual-seed
session_log="$(find "$HOME/.pi/agent/sessions" -type f -name "*${seed_id}.jsonl" -print -quit 2>/dev/null || true)"
if [ -z "$session_log" ]; then
  pi --offline --no-extensions --no-skills --no-prompt-templates --no-context-files --session-id "$seed_id" -p "Initialize isolated Pi virtual-provider verification session." >"$HOME/pi-bootstrap.log" 2>&1 || true
  session_log="$(find "$HOME/.pi/agent/sessions" -type f -name "*${seed_id}.jsonl" -print -quit 2>/dev/null || true)"
fi
test -n "$session_log"
# The seeded session and its broker run with --no-extensions, so a virtual-test
# entry in the UI can only have come from the server's own registry probe.
CODEX_WEB_AGENT_BACKEND=pi CODEX_WEB_OWNER=web PI_BIN=pi PI_OFFLINE=1 \
  codoxear-broker --cwd /workspace -- --offline --no-extensions --no-skills --no-prompt-templates --no-context-files --session "$session_log" \
  >"$HOME/sessiond.log" 2>&1 &
for _ in $(seq 1 120); do
  n=0
  for meta in "$sock_dir"/*.json; do
    test -f "$meta" || continue
    if grep -q session_id "$meta"; then n=$((n + 1)); fi
  done
  test "$n" -ge 1 && break
  sleep 1
done
exec python3 -m codoxear.server
ENTRY
  chmod a+rx "$home_dir/entrypoint.sh"
}

wait_for_server() {
  local code
  for _ in $(seq 1 180); do
    code="$(curl -sS -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/api/me" 2>/dev/null || true)"
    [[ "$code" == 401 ]] && return 0
    sleep 1
  done
  return 1
}
login() {
  curl -fsS -c "$root/cookies.txt" -H 'Content-Type: application/json' \
    --data "{\"password\":\"${password}\"}" "http://127.0.0.1:${port}/api/login" > "$artifacts/login.json" \
    || fail "login failed"
}
# Reads /api/sessions and projects just the Pi launch catalog plus the session
# rows this verifier asserts on.
catalog() { # catalog <out.json>
  curl -sS -b "$root/cookies.txt" "http://127.0.0.1:${port}/api/sessions" > "$1.tmp" 2>/dev/null \
    || { /bin/rm -f "$1.tmp"; return 1; }
  python3 - "$1.tmp" "$1" <<'PY'
import json, sys
raw = json.load(open(sys.argv[1], encoding="utf-8"))
pi = ((raw.get("new_session_defaults") or {}).get("backends") or {}).get("pi") or {}
sessions = [s for s in (raw.get("sessions") or []) if isinstance(s, dict)]
json.dump({
    "provider_models": pi.get("provider_models") or {},
    "provider_choices": pi.get("provider_choices") or [],
    "reasoning_efforts_by_model": pi.get("reasoning_efforts_by_model") or {},
    "model": pi.get("model"),
    "provider_choice": pi.get("provider_choice"),
    "sessions": [
        {
            "session_id": str(s.get("session_id") or ""),
            "agent_backend": s.get("agent_backend"),
            "cwd": str(s.get("cwd") or ""),
            "model": s.get("model"),
            "model_provider": s.get("model_provider"),
            "provider_choice": s.get("provider_choice"),
            "model_provider_choice": s.get("model_provider_choice"),
            "thread_id": s.get("thread_id"),
        }
        for s in sessions
    ],
}, open(sys.argv[2], "w", encoding="utf-8"), indent=2, sort_keys=True)
PY
  /bin/rm -f "$1.tmp"
}
has_provider() { # has_provider <catalog.json> <provider>
  python3 - "$1" "$2" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
print(1 if sys.argv[2] in (data.get("provider_models") or {}) else 0)
PY
}
# Polls the catalog until `provider` appears (or disappears), recording one
# resolved measurement: polls used and wall-clock elapsed.
poll_catalog() { # poll_catalog <label> <want:present|absent> <stop_on_timeout:yes|no> <provider>
  local label="$1" want="$2" stop="$3" provider="$4"
  local start end i flag
  i=0
  start="$(date +%s%N)"
  while (( i < registry_timeout )); do
    i=$((i + 1))
    if ! catalog "$artifacts/$label-poll.json"; then sleep 1; continue; fi
    flag="$(has_provider "$artifacts/$label-poll.json" "$provider" 2>/dev/null || echo 0)"
    if { [[ "$want" == present && "$flag" == 1 ]] || [[ "$want" == absent && "$flag" == 0 ]]; }; then
      end="$(date +%s%N)"
      mv "$artifacts/$label-poll.json" "$artifacts/$label-catalog.json"
      printf '{"label":"%s","polls":%d,"elapsed_ms":%d,"present":%d}\n' \
        "$label" "$i" "$(( (end - start) / 1000000 ))" "$flag" > "$artifacts/$label-timing.json"
      return 0
    fi
    sleep 1
  done
  end="$(date +%s%N)"
  flag=0
  if [[ -f "$artifacts/$label-poll.json" ]]; then
    flag="$(has_provider "$artifacts/$label-poll.json" "$provider" 2>/dev/null || echo 0)"
    mv "$artifacts/$label-poll.json" "$artifacts/$label-catalog.json"
  fi
  printf '{"label":"%s","polls":%d,"elapsed_ms":%d,"present":%d,"timed_out":true}\n' \
    "$label" "$i" "$(( (end - start) / 1000000 ))" "$flag" > "$artifacts/$label-timing.json"
  [[ "$stop" == yes ]] && return 1
  return 0
}
restart_container() { # restart_container <description>
  "${docker[@]}" restart "$container" > "$artifacts/restart-$1.txt" 2>&1 || fail "container restart ($1) failed"
  wait_for_server || fail "server did not come back after restart ($1)"
  login
}

ev() { browser eval "$1" --json > "$artifacts/$2.json" 2>&1 || fail "probe $2 failed"; }
evalv() {
  browser eval "$1" --json 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["result"])' 2>/dev/null || true
}
shot() { browser screenshot "$artifacts/$1.png" > /dev/null 2>&1 || fail "screenshot $1 failed"; }
settle() { browser wait "${1:-450}" > /dev/null 2>&1; }
wait_until() { # wait_until <js expr returning bool> <attempts> <sleep>
  local i
  for i in $(seq 1 "$2"); do
    [[ "$(evalv "$1")" == "True" ]] && return 0
    sleep "$3"
  done
  return 1
}
launch_record_count() {
  "${docker[@]}" exec "$container" sh -lc 'cat "$HOME/.local/share/codoxear/session_launches.jsonl" 2>/dev/null | wc -l' | tr -d '[:space:]'
}
open_dialog() {
  browser click '#newBtn' >/dev/null 2>&1 || fail "could not open the new-session dialog"
  wait_until '(() => { const i=document.getElementById("newSessionModelInput"); const v=document.getElementById("newSessionViewer"); return Boolean(i && v && getComputedStyle(v).display !== "none" && String(i.value||"").trim().length > 0); })()' 60 0.2 \
    || fail "new-session dialog never showed a committed model pair"
  settle 500
}
close_dialog() {
  if [[ "$(evalv '(() => { const v=document.getElementById("newSessionViewer"); return Boolean(v && getComputedStyle(v).display !== "none"); })()')" == "True" ]]; then
    browser click '#newSessionCloseBtn' >/dev/null 2>&1 || fail "could not close the new-session dialog"
    settle 500
  fi
}

# ------------------------------------------------------------------- build/run
printf '%s\n' "$target_commit" > "$artifacts/HEAD.txt"
write_pi_fixture
write_entrypoint

build_context="$root/build-context"
mkdir -p "$build_context/docker"
git -C "$repo_root" archive --format=tar "$target_commit" | tar -x -C "$build_context"
install -m 644 "$repo_root/docker/verify.Dockerfile" "$build_context/docker/verify.Dockerfile"
# The browser loads dist/app.bundle.js; rebuild it from this commit's sources in
# the immutable archive context so the verifier exercises committed source, not
# whatever bundle happens to sit in the checkout.
npx --yes esbuild "$build_context/codoxear/static/app.js" --bundle --minify \
  --outfile="$build_context/codoxear/static/dist/app.bundle.js" --format=esm \
  > "$artifacts/esbuild.log" 2>&1 || fail "esbuild bundle rebuild failed; see $artifacts/esbuild.log"
"${docker[@]}" build --build-arg PI_VERSION=1.5.2 --file "$build_context/docker/verify.Dockerfile" \
  --tag "$image" "$build_context" > "$artifacts/docker-build.log" 2>&1 || fail "Docker build failed"

"${docker[@]}" rm -f "$container" >/dev/null 2>&1 || true
"${docker[@]}" run --detach --name "$container" --publish "127.0.0.1:${port}:${port}" \
  --env HOME=/home/tester --env CODEX_WEB_PASSWORD="$password" --env CODEX_WEB_HOST=0.0.0.0 --env CODEX_WEB_PORT="$port" \
  --env CODEX_WEB_DEFAULT_AGENT_BACKEND=pi --env PYTHONPATH=/workspace --env PYTHONDONTWRITEBYTECODE=1 \
  --mount "type=bind,src=$home_dir,dst=/home/tester" --workdir /workspace "$image" bash /home/tester/entrypoint.sh \
  > "$artifacts/container-id.txt" 2>&1 || fail "container start failed"
wait_for_server || fail "server readiness check failed"
login

# --- A. The server catalog is Pi's runtime registry ---------------------------
poll_catalog cold-registry present yes virtual-test || fail "virtual-test never appeared in the server catalog within ${registry_timeout}s"
cp "$artifacts/cold-registry-catalog.json" "$artifacts/sessions.json"

# --- A2. A probe slower than the cold-wait budget degrades, then upgrades ------
write_slow_load_fixture
"${docker[@]}" exec "$container" sh -lc 'ls "$HOME/.pi/agent/extensions"' > "$artifacts/extensions-a2.txt" 2>&1 || true
restart_container slow-probe
poll_catalog slow-probe-static absent yes virtual-test || true
poll_catalog slow-probe-registry present yes virtual-test || fail "the registry never replaced the cold static projection within ${registry_timeout}s"
# The slow-load fixture is removed again; the fingerprint change re-probes.
/bin/mv "$home_dir/.pi/agent/extensions/zz-slow-load.ts" "$home_dir/zz-slow-load.ts" \
  || fail "could not remove the slow-load fixture"
poll_catalog after-slow-load-removed present yes virtual-test || true

# --- B. Removing the extension removes the provider ---------------------------
# Measured first without a restart: the fingerprint covers the extensions tree,
# so a live server should drop the provider on the next poll.
b_start="$(date +%s%N)"
"${docker[@]}" exec "$container" sh -lc 'mv "$HOME/.pi/agent/extensions/virtual-test.ts" "$HOME/disabled-virtual-test.ts"' \
  || fail "could not disable the virtual-test extension"
for _ in $(seq 1 20); do
  catalog "$artifacts/b-live-poll.json" || true
  if [[ "$(has_provider "$artifacts/b-live-poll.json" virtual-test 2>/dev/null || echo 1)" == 0 ]]; then break; fi
  sleep 1
done
b_end="$(date +%s%N)"
b_live_present="$(has_provider "$artifacts/b-live-poll.json" virtual-test 2>/dev/null || echo 1)"
echo "{\"present_after_live_reprobe\": $b_live_present, \"elapsed_ms\": $(( (b_end - b_start) / 1000000 ))}" > "$artifacts/b-live-observation.json"
cp "$artifacts/b-live-poll.json" "$artifacts/b-live-catalog.json" 2>/dev/null || true

restart_container extension-disabled
poll_catalog no-extension absent yes virtual-test || fail "virtual-test survived a container restart without its extension"
cp "$artifacts/no-extension-catalog.json" "$artifacts/catalog-b.json"

# --- C. The dialog lists the registry, not models.json ------------------------
"${docker[@]}" exec "$container" sh -lc 'mv "$HOME/disabled-virtual-test.ts" "$HOME/.pi/agent/extensions/virtual-test.ts"' \
  || fail "could not restore the virtual-test extension"
restart_container extension-restored
poll_catalog restored present yes virtual-test || fail "the registry did not return after restoring the extension"
cp "$artifacts/restored-catalog.json" "$artifacts/catalog-c.json"

browser set viewport 1280 1000 >/dev/null 2>&1 || true
browser set media light >/dev/null 2>&1 || true
browser open "http://127.0.0.1:${port}/" > "$artifacts/browser-open.txt" 2>&1 || fail "browser open failed"
browser errors --clear --json > "$artifacts/browser-errors-before.json" 2>&1 || true
browser console --clear --json > "$artifacts/browser-console-before.json" 2>&1 || true
browser fill '#pw' "$password" >/dev/null 2>&1 || fail "login password unavailable"
browser click '#loginBtn' >/dev/null 2>&1 || fail "login button unavailable"
settle 3500

DIALOG_PROBE='(() => {
  const q = (s) => document.querySelector(s);
  const input = q("#newSessionModelInput"), menu = q("#newSessionModelMenu"), viewer = q("#newSessionViewer");
  const options = menu ? [...menu.querySelectorAll("[role=option]")] : [];
  return {
    dialogOpen: Boolean(viewer && getComputedStyle(viewer).display !== "none"),
    value: input ? input.value : null,
    expanded: input ? input.getAttribute("aria-expanded") : null,
    menuDisplay: menu ? getComputedStyle(menu).display : null,
    optionCount: options.length,
    options: options.map((n) => ({ id: n.id, label: n.getAttribute("aria-label") })),
    groups: menu ? [...menu.querySelectorAll(".modelMenuGroup")].map((n) => n.textContent) : [],
    reasoning: (q("#newSessionReasoningBtn") || {}).textContent || null,
    browseRestore: input ? input.value : null
  };
})()'

open_dialog
ev "$DIALOG_PROBE" 01-dialog-initial
browser click '#newSessionModelInput' >/dev/null 2>&1 || fail "could not click the model field"
wait_until '(() => { const m=document.getElementById("newSessionModelMenu"); return Boolean(m && getComputedStyle(m).display === "block"); })()' 60 0.15 \
  || fail "model menu did not open on click"
settle 600
ev "$DIALOG_PROBE" 02-dialog-browse
shot 01-dialog-browse
browser press Escape >/dev/null 2>&1 || fail "Escape failed on the model list"
settle 400

# --- D. The composer's /model picker lists provider/id pairs ------------------
close_dialog
catalog "$artifacts/catalog-sessions.json"
seed_session_id="$(python3 - "$artifacts/catalog-sessions.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
for row in data.get("sessions", []):
    if row.get("agent_backend") == "pi" and str(row.get("cwd") or "") == "/workspace":
        print(row.get("session_id") or "")
        break
PY
)"
[[ -n "$seed_session_id" ]] || fail "no seeded Pi session in /workspace to select"
browser click "#sessions .session[data-session-id=\"$seed_session_id\"]" >/dev/null 2>&1 \
  || fail "could not select the seeded Pi session"
settle 1800

PICKER_PROBE='(() => {
  const p = document.getElementById("modelPicker");
  const rows = p ? [...p.querySelectorAll(".modelPickerOption")] : [];
  return {
    display: p ? getComputedStyle(p).display : null,
    visible: Boolean(p && p.getBoundingClientRect().height > 0),
    count: rows.length,
    options: rows.map((n) => String(n.textContent || "").trim()),
    providers: p ? [...p.querySelectorAll(".modelPickerProvider")].map((n) => String(n.textContent || "").trim()) : [],
    composer: String((document.getElementById("msg") || {}).value || "")
  };
})()'
set_composer() { # set_composer <text>
  browser eval "(function(){const t=document.getElementById('msg'); t.focus(); t.value=$1; t.dispatchEvent(new Event('input',{bubbles:true})); return true})()" --json >/dev/null 2>&1 \
    || fail "could not write to the composer"
}
set_composer '"/model "' 
settle 700
ev "$PICKER_PROBE" 03-composer-model
shot 02-composer-model-picker
set_composer '"/model demo"'
settle 700
ev "$PICKER_PROBE" 04-composer-model-demo
set_composer '""'
settle 400

# --- E. A web launch on the virtual model --------------------------------
launch_before="$(launch_record_count)"
open_dialog
ev "$DIALOG_PROBE" 05-dialog-before-launch
browser click '#newSessionModelInput' >/dev/null 2>&1 || fail "could not open the model list for the launch"
wait_until '(() => { const m=document.getElementById("newSessionModelMenu"); return Boolean(m && getComputedStyle(m).display === "block"); })()' 60 0.15 \
  || fail "model menu did not open for the launch"
settle 500
ev "$DIALOG_PROBE" 06-dialog-browse-for-launch
demo_index="$(python3 - "$artifacts/06-dialog-browse-for-launch.json" <<'PY'
import json, sys
payload = json.loads(open(sys.argv[1], encoding="utf-8").read())
if payload.get("success") is not True:
    raise SystemExit(f"unsuccessful probe {sys.argv[1]}: {payload!r}")
for option in payload["data"]["result"]["options"]:
    if str(option.get("label") or "").startswith("demo-sol"):
        print(str(option["id"]).rsplit("-", 1)[-1])
        break
PY
)"
[[ -n "$demo_index" ]] || fail "demo-sol is not in the browse list of the launch dialog"
browser click "#newSessionModelOption-${demo_index}" >/dev/null 2>&1 || fail "could not select demo-sol"
settle 500
ev "$DIALOG_PROBE" 07-dialog-model-chosen
browser fill '#newSessionCwdInput' '/workspace' >/dev/null 2>&1 || fail "could not fill the working directory"
settle 400
wait_until 'document.getElementById("newSessionStartBtn").disabled === false' 60 0.5 || fail "Start never became available"
browser click '#newSessionStartBtn' >/dev/null 2>&1 || fail "could not click Start"
for _ in $(seq 1 120); do
  [[ "$(launch_record_count)" -gt "$launch_before" ]] && break
  sleep 1
done
[[ "$(launch_record_count)" -gt "$launch_before" ]] || fail "the launch never wrote a launch record"
wait_until '(() => { const v=document.getElementById("newSessionViewer"); return Boolean(v && getComputedStyle(v).display === "none"); })()' 60 0.5 || true
settle 800
ev "$DIALOG_PROBE" 08-after-launch
launch_after="$(launch_record_count)"
echo "launch_records_before=${launch_before} launch_records_after=${launch_after}" > "$artifacts/launch-counts.txt"
# A web launch binds a broker asynchronously; the row follows within a poll.
for _ in $(seq 1 60); do
  catalog "$artifacts/catalog-launch.json" || true
  if python3 - "$artifacts/catalog-launch.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
ok = any(
    str(row.get("model_provider") or row.get("model_provider_choice") or "") == "virtual-test"
    and str(row.get("model") or "") == "demo-sol"
    for row in data.get("sessions", [])
)
raise SystemExit(0 if ok else 1)
PY
  then break; fi
  sleep 1
done

# --- E2. The live Pi behind that session resolves the virtual model -----------
# The row and the launch record are the server's view. Pi's own session log is
# written by the launched Pi process, so a `model_change` naming the virtual
# provider there is the running agent's own statement that it accepted it.
launch_session_id="$(python3 - "$artifacts/catalog-launch.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
for row in data.get("sessions", []):
    if str(row.get("model_provider") or "") == "virtual-test" and str(row.get("model") or "") == "demo-sol":
        print(row.get("session_id") or "")
        break
PY
)"
[[ -n "$launch_session_id" ]] || fail "no launched session on virtual-test/demo-sol to probe"
echo "$launch_session_id" > "$artifacts/e2-session-id.txt"
for _ in $(seq 1 30); do
  if curl -fsS -b "$root/cookies.txt" -H 'Content-Type: application/json' \
      --data '{"text":"ping","send_id":"docker-pi-virtual-probe"}' \
      "http://127.0.0.1:${port}/api/sessions/${launch_session_id}/send" > "$artifacts/e2-send.json" 2>"$artifacts/e2-send-error.txt"; then
    break
  fi
  sleep 1
done
# A fresh Pi TUI writes its session file only at the first assistant row, and
# this fixture model cannot produce one, so the log is expected to stay absent:
# recorded as an observation, not asserted on.
for _ in $(seq 1 20); do
  "${docker[@]}" exec "$container" sh -lc 'grep -rl "provider.:.virtual-test" "$HOME/.pi/agent/sessions" 2>/dev/null | head -1' \
    > "$artifacts/e2-log-path.txt" 2>/dev/null || true
  [[ -s "$artifacts/e2-log-path.txt" ]] && break
  sleep 1
done
"${docker[@]}" exec "$container" sh -lc 'grep -rh "virtual-test" "$HOME/.pi/agent/sessions" 2>/dev/null | head -20' \
  > "$artifacts/e2-model-rows.txt" 2>&1 || true

browser errors --json > "$artifacts/browser-errors.json" 2>&1 || true
browser console --json > "$artifacts/browser-console.json" 2>&1 || true
capture_container_diagnostics

# ---------------------------------------------------------------- assertions
python3 - "$artifacts" <<'PY'
import json, sys
from pathlib import Path

artifacts = Path(sys.argv[1])

def load(name):
    payload = json.loads((artifacts / f"{name}.json").read_text(encoding="utf-8"))
    if payload.get("success") is not True:
        raise SystemExit(f"unsuccessful probe {name}: {payload!r}")
    return payload["data"]["result"]

def maybe(name, default=None):
    try:
        return load(name)
    except Exception:
        return default

def catalog(name):
    return json.loads((artifacts / name).read_text(encoding="utf-8"))

checks: dict[str, dict] = {}

def check(name, ok, observed, expected=None):
    entry = {"ok": bool(ok), "observed": observed}
    if expected is not None:
        entry["expected"] = expected
    checks[name] = entry

def timing(label):
    try:
        return json.loads((artifacts / f"{label}-timing.json").read_text(encoding="utf-8"))
    except Exception:
        return {}

DEMO_LEVELS = ["minimal", "xhigh", "max"]

# --- A -----------------------------------------------------------------------
a = catalog("cold-registry-catalog.json")
pm = a.get("provider_models") or {}
eff = a.get("reasoning_efforts_by_model") or {}
choices = a.get("provider_choices") or []
a_timing = timing("cold-registry")
check("A_registry_virtual_provider_models", pm.get("virtual-test") == ["demo-sol", "demo-luna"],
      pm.get("virtual-test"), ["demo-sol", "demo-luna"])
check("A_registry_models_json_provider_models", pm.get("fixture-provider") == ["fixture-model"],
      pm.get("fixture-provider"), ["fixture-model"])
check("A_registry_scoped_efforts_demo_sol", eff.get("virtual-test/demo-sol") == DEMO_LEVELS,
      eff.get("virtual-test/demo-sol"), DEMO_LEVELS)
check("A_registry_scoped_efforts_demo_luna", eff.get("virtual-test/demo-luna") == DEMO_LEVELS,
      eff.get("virtual-test/demo-luna"), DEMO_LEVELS)
check("A_registry_bare_efforts_demo_sol", eff.get("demo-sol") == DEMO_LEVELS,
      eff.get("demo-sol"), DEMO_LEVELS)
check("A_registry_provider_choices", {"virtual-test", "fixture-provider"} <= set(choices),
      choices, "contains virtual-test and fixture-provider")
check("A_registry_reached_by_polling", bool(a_timing) and a_timing.get("present") == 1,
      {"polls": a_timing.get("polls"), "elapsed_ms": a_timing.get("elapsed_ms")}, "present within budget")

# --- A2 ----------------------------------------------------------------------
a2_first = catalog("slow-probe-static-catalog.json")
a2_first_pm = a2_first.get("provider_models") or {}
a2_timing = timing("slow-probe-static")
a2_up = catalog("slow-probe-registry-catalog.json")
a2_up_pm = a2_up.get("provider_models") or {}
a2_up_timing = timing("slow-probe-registry")
check("A2_cold_poll_serves_the_static_projection",
      "virtual-test" not in a2_first_pm and a2_first_pm.get("fixture-provider") == ["fixture-model"],
      {"provider_models": a2_first_pm, "elapsed_ms": a2_timing.get("elapsed_ms")},
      "no virtual-test, fixture-provider from models.json")
check("A2_later_poll_serves_the_registry",
      a2_up_pm.get("virtual-test") == ["demo-sol", "demo-luna"],
      {"provider_models": a2_up_pm, "polls": a2_up_timing.get("polls"), "elapsed_ms": a2_up_timing.get("elapsed_ms")},
      {"virtual-test": ["demo-sol", "demo-luna"]})

# --- B -----------------------------------------------------------------------
b = catalog("catalog-b.json")
b_pm = b.get("provider_models") or {}
b_choices = b.get("provider_choices") or []
b_live = json.loads((artifacts / "b-live-observation.json").read_text(encoding="utf-8")) \
    if (artifacts / "b-live-observation.json").exists() else {}
check("B_restart_without_extension_drops_virtual_test",
      "virtual-test" not in b_pm and "virtual-test" not in b_choices,
      {"provider_models": b_pm, "provider_choices": b_choices})
check("B_fixture_provider_survives", b_pm.get("fixture-provider") == ["fixture-model"],
      b_pm.get("fixture-provider"), ["fixture-model"])

# --- C -----------------------------------------------------------------------
c0 = load("01-dialog-initial")
c1 = load("02-dialog-browse")
labels = [str(o.get("label") or "") for o in c1.get("options") or []]
groups = [str(g or "") for g in c1.get("groups") or []]
check("C_dialog_opens_on_the_models_json_pair",
      (c0.get("value") or "").strip() == "fixture-model · fixture-provider",
      c0.get("value"), "fixture-model · fixture-provider")
check("C_browse_lists_virtual_models",
      any(l.startswith("demo-sol") for l in labels) and any(l.startswith("demo-luna") for l in labels),
      labels)
check("C_browse_groups_under_virtual_test", "virtual-test" in groups, groups)
check("C_browse_still_lists_the_models_json_model",
      any(l.startswith("fixture-model") for l in labels), labels)

# --- D -----------------------------------------------------------------------
d1 = load("03-composer-model")
d2 = load("04-composer-model-demo")
d1_opts = [str(o) for o in d1.get("options") or []]
d2_opts = [str(o) for o in d2.get("options") or []]
check("D_composer_picker_lists_virtual_pairs",
      "virtual-test/demo-sol" in d1_opts and "virtual-test/demo-luna" in d1_opts, d1_opts)
check("D_composer_picker_narrows_to_the_demo_models",
      d2_opts == ["virtual-test/demo-sol", "virtual-test/demo-luna"], d2_opts,
      ["virtual-test/demo-sol", "virtual-test/demo-luna"])

# --- E -----------------------------------------------------------------------
records = []
for line in (artifacts / "launch-records.txt").read_text(encoding="utf-8", errors="replace").splitlines():
    line = line.strip()
    if not line.startswith("{"):
        continue
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        continue
    # The dump interleaves broker sidecars (parsed by E2) with launch attempts.
    if record.get("type") == "launch_attempt":
        records.append(record)
e_records = [r for r in records
             if str(r.get("model") or "") == "demo-sol"
             and str(r.get("model_provider") or r.get("provider_choice") or "") == "virtual-test"]
check("E_launch_record_names_the_virtual_provider_model", bool(e_records),
      {"matching": len(e_records), "all": [{k: r.get(k) for k in ("state", "model", "model_provider", "provider_choice", "agent_backend", "cwd")} for r in records]})
e_cat = catalog("catalog-launch.json")
rows = [r for r in e_cat.get("sessions", [])
        if str(r.get("model_provider") or r.get("model_provider_choice") or "") == "virtual-test"
        and str(r.get("model") or "") == "demo-sol"]
check("E_session_row_bound_on_the_virtual_provider_model", bool(rows), rows)
chosen = load("07-dialog-model-chosen")
after = load("08-after-launch")
check("E_dialog_closed_after_the_launch", after.get("dialogOpen") is False, after.get("dialogOpen"))
check("E_dialog_committed_the_virtual_pair",
      (chosen.get("value") or "").strip() == "demo-sol · virtual-test",
      chosen.get("value"), "demo-sol · virtual-test")

# --- E2 ----------------------------------------------------------------------
# The launched broker's sidecar carries `live_run_settings`, which the broker
# maintains from Pi's own bridge reply inside the running process. It is
# therefore the live Pi's statement about the model it is running, not a replay
# of the server's launch request.
sidecars = []
for line in (artifacts / "launch-records.txt").read_text(encoding="utf-8", errors="replace").splitlines():
    line = line.strip()
    if line.startswith('{"session_id"'):
        try:
            sidecars.append(json.loads(line))
        except json.JSONDecodeError:
            pass
launched_sidecars = [
    sc for sc in sidecars
    if isinstance(sc.get("live_run_settings"), dict)
    and sc["live_run_settings"].get("model_provider") == "virtual-test"
    and sc["live_run_settings"].get("model") == "demo-sol"
]
pi_agents = []
for line in (artifacts / "launch-records.txt").read_text(encoding="utf-8", errors="replace").splitlines():
    line = line.strip()
    if not line.startswith('{"agent_backend"'):
        continue
    try:
        rec = json.loads(line)
    except json.JSONDecodeError:
        continue
    if rec.get("state") == "broker_meta_bound" and rec.get("agent_pid"):
        pi_agents.append({"agent_pid": rec["agent_pid"], "model_provider": rec.get("model_provider"),
                          "model": rec.get("model"), "launch_id": rec.get("launch_id"),
                          "submitted_user_messages": rec.get("submitted_user_messages")})
model_rows = [line for line in (artifacts / "e2-model-rows.txt").read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
changes = []
for line in model_rows:
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        continue
    if row.get("type") == "model_change":
        changes.append({"provider": row.get("provider"), "modelId": row.get("modelId")})
check("E2_live_pi_reports_the_virtual_model",
      bool(launched_sidecars) and any(a.get("launch_id") for a in pi_agents),
      {
          "bridge_live_run_settings": [sc.get("live_run_settings") for sc in sidecars],
          "launched_sidecar_count": len(launched_sidecars),
          "pi_agent_processes": pi_agents,
          "seeded_sidecar_live_settings": [
              sc.get("live_run_settings") for sc in sidecars if not sc.get("launch_id")
          ],
      },
      {"live_run_settings": {"model_provider": "virtual-test", "model": "demo-sol"}, "agent_pid": "present"})

report = {
    "commit": artifacts.joinpath("HEAD.txt").read_text(encoding="utf-8").strip()
        if artifacts.joinpath("HEAD.txt").exists() else None,
    "checks": checks,
    "observations": {
        "registry_cold_start": a_timing,
        "static_then_registry": {"first": a2_timing, "registry": a2_up_timing},
        "extension_removed_without_restart": b_live,
        "catalog_A": {"provider_models": pm, "provider_choices": choices,
                      "reasoning_efforts_by_model": eff},
        "catalog_B": {"provider_models": b_pm, "provider_choices": b_choices},
        "dialog_browse": {"value_before": c0.get("value"), "option_count": c1.get("optionCount"),
                          "labels": labels, "groups": groups, "reasoning": c0.get("reasoning")},
        "composer_picker": {"all": d1_opts, "query_demo": d2_opts},
        "launch_records": records,
        "launch_rows": rows,
        "launch_session_id": (artifacts / "e2-session-id.txt").read_text(encoding="utf-8").strip()
            if (artifacts / "e2-session-id.txt").exists() else None,
        "live_pi_model_change_rows": changes,
        "launched_pi_wrote_session_log": bool((artifacts / "e2-log-path.txt").read_text(encoding="utf-8").strip())
            if (artifacts / "e2-log-path.txt").exists() else False,
        "e2_send_response": (artifacts / "e2-send.json").read_text(encoding="utf-8").strip()
            if (artifacts / "e2-send.json").exists() else None,
        "skipped": {
            "F_context_window": "skipped: the fixture model cannot answer, so no assistant row exists to project a context window from; tests/test_pi_model_registry.py::test_token_update_uses_the_registry_window_of_a_virtual_model covers the projection",
        },
    },
}
failed = [name for name, entry in checks.items() if not entry["ok"]]
report["failed"] = failed
(artifacts / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

for name, entry in checks.items():
    print(("PASS " if entry["ok"] else "FAIL ") + name + " -> " + json.dumps(entry["observed"]))
print(f"artifacts: {artifacts}")
if failed:
    raise SystemExit("failed checks: " + ", ".join(failed))
PY

echo "Pi runtime-registry behavior verified; artifacts in $artifacts"
