#!/usr/bin/env bash
# Docker-isolated behavioral verifier for authoritative "Restate last request".
# A healthy click quotes U2. After U3 is appended to the same Pi transcript and
# the server is paused, a click must never silently stage the old quote. Check
# the recovered U3 quote even when the paused contract fails.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/docker_restate_stale_verify.sh [commit]

Environment:
  CODOXEAR_VERIFY_PORT       Loopback port (default: 19681; never 8743)
  CODOXEAR_VERIFY_IMAGE      Image tag (default: codoxear-restate-stale:<commit>)
  CODOXEAR_VERIFY_PASSWORD   Login password (default: docker-verify-password)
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
port="${CODOXEAR_VERIFY_PORT:-19681}"
password="${CODOXEAR_VERIFY_PASSWORD:-docker-verify-password}"
image="${CODOXEAR_VERIFY_IMAGE:-codoxear-restate-stale:${short_commit}}"
if [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 || port == 8743 )); then
  echo "refusing invalid or live Codoxear port: $port" >&2
  exit 2
fi
if ! command -v agent-browser >/dev/null; then
  echo "agent-browser is required" >&2
  exit 2
fi

root="$(mktemp -d /tmp/codoxear-restate-stale.XXXXXX)"
artifacts="$(mktemp -d /tmp/codoxear-restate-stale-results.XXXXXX)"
home_dir="$root/home"
container="codoxear-restate-stale-${short_commit}-${port}-${root##*.}"
browser_session="restate-${root##*.}"
base="http://127.0.0.1:${port}"
u1='the tail page fetches are slow once the log passes 200 MB. make them fast.'
u2='and does that hold for the pi log path too?'
u3='request three gamma: the newest request'
readonly -a docker=(sudo docker)

browser() {
  local -a launch=()
  if [[ "$1" == open ]]; then
    launch=(--profile "$root/browser-profile" --headed false)
  fi
  env -u AGENT_BROWSER_CDP -u AGENT_BROWSER_AUTO_CONNECT -u AGENT_BROWSER_PROVIDER \
    -u AGENT_BROWSER_PROFILE -u AGENT_BROWSER_STATE -u AGENT_BROWSER_SESSION_NAME -u AGENT_BROWSER_PROXY \
    AGENT_BROWSER_SOCKET_DIR="$root/browser-sockets" AGENT_BROWSER_DEFAULT_TIMEOUT=20000 \
    agent-browser --session "$browser_session" --config "$root/browser.json" "${launch[@]}" "$@"
}

container_started=0
browser_started=0
cleanup() {
  local rc=$? result=0
  if (( container_started )); then
    "${docker[@]}" unpause "$container" >/dev/null 2>&1 || true
    "${docker[@]}" logs "$container" > "$artifacts/server.log" 2>&1 || true
  fi
  if (( browser_started )); then
    browser close > "$artifacts/browser-close.txt" 2>&1 || result=1
  fi
  if (( container_started )); then
    "${docker[@]}" rm -f "$container" > "$artifacts/container-remove.txt" 2>&1 || result=1
    for name in pi-bootstrap.log sessiond.log; do
      [[ ! -r "$home_dir/$name" ]] || cp "$home_dir/$name" "$artifacts/$name" || true
    done
  fi
  /bin/rm -rf "$root" || sudo /bin/rm -rf "$root" || result=1
  if (( result )); then
    echo 'FAIL: cleanup did not complete; inspect the cleanup logs' >&2
    rc=1
  else
    echo 'cleanup: browser closed, container removed, and private temp directory deleted (if started)'
  fi
  printf 'artifacts: %s\n' "$artifacts"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

wait_for_server() {
  local code
  for _ in $(seq 1 120); do
    code="$(curl --noproxy '*' --max-time 2 -sS -o /dev/null -w '%{http_code}' "$base/api/me" 2>/dev/null || true)"
    [[ "$code" == "401" ]] && return 0
    [[ "$("${docker[@]}" inspect -f '{{.State.Running}}' "$container")" == true ]] || break
    sleep 1
  done
  return 1
}

umask 077
mkdir -p "$home_dir/.pi/agent" "$home_dir/.local/share" "$root/browser-sockets"
printf '{}\n' > "$root/browser.json"
# Synthetic config: the offline bootstrap writes the Pi JSONL header without
# consulting any real session, provider, model config, or credentials.
cat > "$home_dir/.pi/agent/settings.json" <<'JSON'
{"defaultProvider":"fixture","defaultModel":"fixture","quietStartup":true,"defaultProjectTrust":"always","retry":{"enabled":false}}
JSON
cat > "$home_dir/.pi/agent/models.json" <<'JSON'
{"providers":{"fixture":{"baseUrl":"http://127.0.0.1:1/v1","apiKey":"fixture-only","api":"openai-completions","models":[{"id":"fixture","reasoning":false,"contextWindow":100000,"maxTokens":4096,"input":["text"]}]}}}
JSON

printf 'target: %s at %s\n' "$target_commit" "$base"
build_context="$root/build-context"
mkdir -p "$build_context"
git -C "$repo_root" archive --format=tar "$target_commit" | tar -x -C "$build_context"
# The browser loads the tracked bundle, which may predate the commit's ESM.
if ! (
  cd "$build_context"
  npm_config_cache="$root/npm-cache" npx --yes esbuild codoxear/static/app.js --bundle --format=esm \
    --outfile=codoxear/static/dist/app.bundle.js
) > "$artifacts/bundle-build.log" 2>&1; then
  fail "bundle rebuild failed; see $artifacts/bundle-build.log"
fi

"${docker[@]}" build --file "$build_context/docker/verify.Dockerfile" --tag "$image" "$build_context" \
  > "$artifacts/docker-build.log" 2>&1 || fail "Docker image build failed; see $artifacts/docker-build.log"

"${docker[@]}" run --detach \
  --name "$container" \
  --publish "127.0.0.1:${port}:${port}" \
  --env HOME=/home/tester \
  --env CODEX_WEB_PASSWORD="$password" \
  --env CODEX_WEB_HOST=0.0.0.0 \
  --env CODEX_WEB_PORT="$port" \
  --env CODEX_WEB_DEFAULT_AGENT_BACKEND=pi \
  --env PYTHONPATH=/workspace \
  --env PYTHONDONTWRITEBYTECODE=1 \
  --mount "type=bind,src=$home_dir,dst=/home/tester" \
  --workdir /workspace \
  "$image" \
  bash -c '
    set -eu
    cd /workspace
    export PYTHONPATH=/workspace
    pi --offline --no-extensions --no-skills --no-prompt-templates --no-context-files \
      --session-id restate-verify -p "Initialize fixture session." \
      >"$HOME/pi-bootstrap.log" 2>&1 || true
    session_log="$(find "$HOME/.pi/agent/sessions" -type f -name "*restate-verify.jsonl" -print -quit)"
    test -n "$session_log"
    python3 - "$session_log" "$1" "$2" <<'"'"'PY'"'"'
import json
import sys
from datetime import datetime, timedelta, timezone

path, u1, u2 = sys.argv[1:]
rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
last_id = rows[-1].get("id") if rows else None
base = datetime(2026, 1, 2, 10, 0, tzinfo=timezone.utc)


def append(role, text, stop_reason, minutes, ident):
    global last_id
    message = {"role": role, "stopReason": stop_reason, "content": [{"type": "text", "text": text}]}
    if role == "assistant":
        # The Pi TUI sums usage for every assistant row it replays.
        message.update({
            "provider": "fixture",
            "model": "fixture",
            "usage": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "cost": {"total": 0}},
        })
    rows.append({
        "type": "message",
        "id": ident,
        "parentId": last_id,
        "timestamp": (base + timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z"),
        "message": message,
    })
    last_id = ident


append("user", u1, None, 0, "fx-u1")
append("assistant", "Start by finding where the tail window is read, then compare a positioned read.", "toolUse", 1, "fx-c1")
append("assistant", "It re-decodes the last 64 KB block per event; the cache went stale on append.", "toolUse", 2, "fx-c2")
append("assistant", "Result: tail paging is one positioned scan per page. p95 first paint 1.9 s to 140 ms.", "stop", 3, "fx-f1")
append("user", u2, None, 4, "fx-u2")
append("assistant", "Checking the Pi binding next: it shares the window reader but flushes per message.", "toolUse", 5, "fx-c3")
append("assistant", "Result: yes. The Pi path shares the reader, so the same offset predicate applies.", "stop", 6, "fx-f2")
with open(path, "w", encoding="utf-8") as handle:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
PY
    CODEX_WEB_AGENT_BACKEND=pi CODEX_WEB_OWNER=web PI_BIN=pi PI_OFFLINE=1 \
      codoxear-broker --cwd /workspace -- \
        --offline --no-extensions --no-skills --no-prompt-templates --no-context-files \
        --session "$session_log" >"$HOME/sessiond.log" 2>&1 &
    for _ in $(seq 1 120); do
      meta="$(find "$HOME/.local/share/codoxear/socks" -maxdepth 1 -type f -name "*.json" -print -quit 2>/dev/null || true)"
      if test -n "$meta" && grep -Eq "\\\"session_id\\\"[[:space:]]*:[[:space:]]*\\\"[^\\\"]+\\\"" "$meta"; then
        break
      fi
      sleep 1
    done
    test -n "${meta:-}" && grep -Eq "\\\"session_id\\\"[[:space:]]*:[[:space:]]*\\\"[^\\\"]+\\\"" "$meta"
    exec python3 -m codoxear.server
  ' fixture "$u1" "$u2" > "$artifacts/container-id.txt" || fail 'container start failed'
container_started=1
wait_for_server || fail 'server readiness check failed'

# Keep browser commands off stdout; keep the raw DOM observations in artifacts.
ui() {
  browser "$@" >> "$artifacts/browser.log" 2>&1 || fail "browser command failed: $1 (${2:-})"
}
read_state='() => {
  const pill = document.querySelector(".pcRestatePill");
  const toast = document.getElementById("toast");
  return {
    chipHidden: pill.hidden,
    chipTitle: pill.getAttribute("title"),
    chipText: pill.querySelector(".pcRestateText").textContent,
    restateActive: document.getElementById("restateBtn").classList.contains("active"),
    toastText: toast.checkVisibility({checkOpacity: true, checkVisibilityCSS: true}) ? toast.innerText.trim() : "",
  };
}'

observe() {
  browser eval "$2" --json > "$artifacts/$1.json" 2>&1 || fail "could not observe $1"
}

field() {
  python3 - "$artifacts/$1.json" "$2" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    data = json.load(handle)
result = data["data"]["result"][sys.argv[2]]
print("" if result is None else result)
PY
}

assert_quote() {
  local title
  title="$(field "$1" chipTitle)"
  [[ "$(field "$1" chipHidden)" == False && "$(field "$1" restateActive)" == True \
    && "$title" == "Quotes: $2" && "$(field "$1" chipText)" == 'Restate last request' ]] ||
    fail "$1: expected visible active restate chip titled \"Quotes: $2\"; observed title=\"$title\""
  printf '%s: chip title="%s"; text="%s"\n' "$1" "$title" "$(field "$1" chipText)"
}

# 1. Open the actual sidebar row and ensure the SW controls the page before
# the first click, otherwise that click cannot seed its cache.
browser_started=1
ui open "$base/"
ui fill '#pw' "$password"
ui click '#loginBtn'
ui wait '#sessions .session'
ui wait --fn 'Boolean(navigator.serviceWorker.controller)'
ui click '#sessions .session'
ui wait '#chatInner .msg-row.user'
observe 01-session '(() => ({
  swControlled: Boolean(navigator.serviceWorker.controller),
  userRows: Array.from(document.querySelectorAll("#chatInner .msg-row.user"), row => row.innerText.trim()).join("\n"),
}))()'
[[ "$(field 01-session swControlled)" == True && "$(field 01-session userRows)" == *"$u1"*"$u2"* ]] ||
  fail 'seeded requests did not render in a service-worker-controlled page'
printf '1. opened seeded Pi session; service worker controls page\n   U1: %s\n   U2: %s\n' "$u1" "$u2"

# 2–3. Stage U2 and then discard it, so a later U2 chip must be a new stage.
ui click '#restateBtn'
ui wait '.pcRestatePill:not([hidden])'
observe 02-pre-pause "($read_state)()"
assert_quote 02-pre-pause "$u2"
ui screenshot "$artifacts/02-pre-pause.png"
# Diagnostic only: authoritative reads may legitimately bypass this cache on
# fixed commits. Inspect Cache Storage without issuing another last-user GET.
observe 02-api-cache '(async () => {
  const cache = await caches.has("codoxear-api-v1") ? await caches.open("codoxear-api-v1") : null;
  const key = cache && (await cache.keys()).find(req => new URL(req.url).pathname.endsWith("/messages/last-user"));
  const payload = key && await (await cache.match(key)).json();
  return {url: key?.url || null, requestText: payload?.message?.text || null};
})()'
ui click '.pcRestatePill .stagedAttachmentRemove'
ui wait --fn 'Boolean(document.querySelector(".pcRestatePill[hidden]"))'
printf '3. discarded U2 chip\n'

# 4. Extend the very same bound JSONL, without sending anything through Pi.
"${docker[@]}" exec -i "$container" python3 - "$u3" > "$artifacts/04-append.json" <<'PY' || fail 'could not append U3'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

path, = (Path.home() / ".pi/agent/sessions").rglob("*restate-verify.jsonl")
with path.open("a+", encoding="utf-8") as handle:
    handle.seek(0)
    rows = [json.loads(line) for line in handle if line.strip()]
    assert any(row.get("id") == "fx-u2" for row in rows)
    assert not any(row.get("id") == "fx-u3" for row in rows)
    parent = next(row["id"] for row in reversed(rows) if row.get("id"))
    row = {
        "type": "message",
        "id": "fx-u3",
        "parentId": parent,
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "message": {"role": "user", "stopReason": None, "content": [{"type": "text", "text": sys.argv[1]}]},
    }
    print(json.dumps(row), file=handle)
    print(json.dumps(row))
PY
printf '4. appended U3: %s\n' "$u3"

# 5–6. Pause Docker, keeping navigator.onLine true. Watch the app's toast
# before clicking since setToast clears it after 2.2 seconds.
"${docker[@]}" pause "$container" >/dev/null || fail 'could not pause container'
ui wait 12000
# Timeout-marked fallbacks are deliberately not outage-icon evidence. Prove
# the server stopped answering independently; record the icon as diagnostic.
if curl --noproxy '*' --max-time 2 -sS -o /dev/null "$base/api/me" > "$artifacts/05-server-probe.txt" 2>&1; then
  fail 'server answered while the container was paused'
fi
observe 05-outage '({
  onLine: navigator.onLine,
  swControlled: Boolean(navigator.serviceWorker.controller),
  statusHidden: document.getElementById("networkStatus").hidden,
})'
[[ "$(field 05-outage onLine)" == True && "$(field 05-outage swControlled)" == True ]] || fail 'paused test lost browser link or service-worker control'
printf '5. paused container; server stopped responding; connection icon hidden=%s\n' "$(field 05-outage statusHidden)"
ui eval "((readState) => {
  const btn = document.getElementById('restateBtn');
  btn.addEventListener('click', () => {
    window.restateOutcome = new Promise(resolve => {
      const preClickToast = readState().toastText;
      const started = performance.now();
      let lastVisibleToast = '';
      function sample() {
        const state = readState();
        if (state.toastText && state.toastText !== preClickToast) lastVisibleToast = state.toastText;
        const elapsedMs = Math.round(performance.now() - started);
        const newQuote = state.chipTitle === 'Quotes: $u3';
        if ((!state.chipHidden && !newQuote) || (state.restateActive && state.chipTitle === 'Quotes: $u2') ||
            /restate|error|timeout|deadline/i.test(lastVisibleToast) || elapsedMs >= 20000) {
          resolve({...state, toastText: lastVisibleToast, elapsedMs});
        } else {
          setTimeout(sample, 25);
        }
      }
      setTimeout(sample, 0);
    });
  }, {capture: true, once: true});
})($read_state)"
ui click '#restateBtn'
observe 06-paused-click 'window.restateOutcome'
ui screenshot "$artifacts/06-paused-click.png"
paused_hidden="$(field 06-paused-click chipHidden)"
paused_title="$(field 06-paused-click chipTitle)"
paused_active="$(field 06-paused-click restateActive)"
paused_toast="$(field 06-paused-click toastText)"
printf '6. paused click: hidden=%s; chip title="%s"; active=%s; toast="%s"\n' \
  "$paused_hidden" "$paused_title" "$paused_active" "$paused_toast"

# 7. Record the contract failure without exiting, so recovery is always tested.
status=0
if [[ "$paused_hidden" != True && "$paused_title" != "Quotes: $u3" ]] ||
   [[ "$paused_active" == True && "$paused_title" == "Quotes: $u2" ]] ||
   [[ ! "${paused_toast,,}" =~ restate|error|timeout|deadline ]]; then
  printf 'FAIL: step 7: paused restate must not stage U2 and must show a visible failure toast; observed chip title="%s", toast="%s"\n' \
    "$paused_title" "$paused_toast" >&2
  status=1
fi

# 8–9. Let the connection recover and clear any stale chip before re-clicking.
"${docker[@]}" unpause "$container" >/dev/null || fail 'could not unpause container'
ui wait 20000
ui wait --fn 'Boolean(document.querySelector("#networkStatus[hidden]"))'
if [[ "$paused_hidden" != True ]]; then
  ui click '.pcRestatePill .stagedAttachmentRemove'
fi
ui wait --fn 'Boolean(document.querySelector(".pcRestatePill[hidden]"))'
ui click '#restateBtn'
ui wait '.pcRestatePill:not([hidden])'
observe 08-recovered "($read_state)()"
ui screenshot "$artifacts/08-recovered.png"
assert_quote 08-recovered "$u3"
if (( ! status )); then
  echo 'PASS: paused restate did not quote U2 and showed a visible failure; recovered restate quoted U3'
fi
exit "$status"
