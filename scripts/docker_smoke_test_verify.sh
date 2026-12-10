#!/usr/bin/env bash
# Exercise the real smoke command against Docker-isolated normal/rest servers,
# including a persistent browser profile with stale service-worker cache entries.
set -euo pipefail

case "${1:-}" in
  -h|--help)
    echo "Usage: scripts/docker_smoke_test_verify.sh [commit]"
    echo "CODOXEAR_SMOKE_VERIFY_PORT defaults to 19693 (never 8743)."
    exit 0
    ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
commit="$(git -C "$repo_root" rev-parse --verify "${1:-HEAD}^{commit}")"
short_commit="${commit:0:12}"
port="${CODOXEAR_SMOKE_VERIFY_PORT:-19693}"
if [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 || port == 8743 )); then
  echo "refusing invalid or live server port: $port" >&2
  exit 2
fi
if [[ -n "${CODEXEAR_APP_DIR:-}${CODEX_WEB_APP_DIR:-}" ]]; then
  echo "refusing host app-dir override" >&2
  exit 2
fi
for tool in git docker npx agent-browser python3; do
  command -v "$tool" >/dev/null || { echo "required tool missing: $tool" >&2; exit 2; }
done
if docker info >/dev/null 2>&1; then
  readonly -a docker=(docker)
else
  readonly -a docker=(sudo docker)
fi

root="$(mktemp -d /tmp/codoxear-smoke-build.XXXXXX)"
artifacts="$(mktemp -d /tmp/codoxear-smoke-results.XXXXXX)"
image="codoxear-smoke-verify:${short_commit}"
container="codoxear-smoke-verify-$$"
password=docker-smoke-password
base="http://127.0.0.1:$port"
browser_session="codoxear-smoke-verify-$$"
export AGENT_BROWSER_PROFILE="$root/browser-profile"

browser() {
  AGENT_BROWSER_SESSION="$browser_session" agent-browser "$@"
}
cleanup() {
  browser snapshot > "$artifacts/browser-final.txt" 2>&1 || true
  browser errors --json > "$artifacts/browser-errors.json" 2>&1 || true
  browser console --json > "$artifacts/browser-console.json" 2>&1 || true
  browser close >/dev/null 2>&1 || true
  "${docker[@]}" logs "$container" > "$artifacts/container-final.log" 2>&1 || true
  "${docker[@]}" rm -f "$container" >/dev/null 2>&1 || true
  /bin/rm -rf "$root"
}
trap cleanup EXIT
trap 'echo "FAIL: smoke verification; artifacts=$artifacts" >&2' ERR

ctx="$root/context"
mkdir -p "$ctx"
git -C "$repo_root" archive "$commit" | tar -x -C "$ctx"
# Test the working smoke command and its shell tests, even before committing;
# application code comes exclusively from the requested commit.
install -m 755 "$repo_root/scripts/smoke_test.sh" "$ctx/scripts/smoke_test.sh"
install -m 644 "$repo_root/tests/test_smoke_test_script.py" "$ctx/tests/test_smoke_test_script.py"
npx --yes esbuild "$ctx/codoxear/static/app.js" --bundle --minify \
  --outfile="$ctx/codoxear/static/dist/app.bundle.js" --format=esm \
  > "$artifacts/esbuild.log" 2>&1
"${docker[@]}" build -f "$ctx/docker/verify.Dockerfile" -t "$image" "$ctx" \
  > "$artifacts/docker-build.log" 2>&1

start_server() {
  local mode="$1"
  "${docker[@]}" run -d --name "$container" \
    -p "127.0.0.1:${port}:${port}" \
    -e CODEX_WEB_HOST=0.0.0.0 -e CODEX_WEB_PORT="$port" \
    -e CODEX_WEB_PASSWORD="$password" -e SMOKE_MODE="$mode" \
    "$image" bash -c '
      set -eu
      if [[ "$SMOKE_MODE" == rest ]]; then
        export CODOXEAR_REST_WINDOW="$(python3 -c '\''from datetime import datetime, timedelta; n=datetime.now(); print((n-timedelta(hours=2)).strftime("%H:%M")+"-"+(n+timedelta(hours=2)).strftime("%H:%M"))'\'')"
      else
        unset CODOXEAR_REST_WINDOW
        mkdir -p "$HOME/.pi/agent"
        printf '\''{"defaultProvider":"openai","defaultModel":"gpt-4o","quietStartup":true}\n'\'' > "$HOME/.pi/agent/settings.json"
        CODEX_WEB_AGENT_BACKEND=pi CODEX_WEB_OWNER=web PI_OFFLINE=1 \
          codoxear-broker --cwd /workspace -- --offline --no-extensions --no-skills \
          --no-prompt-templates --no-context-files > /tmp/smoke-broker.log 2>&1 &
      fi
      exec python3 -m codoxear.server
    ' > "$artifacts/$mode-container-id.txt"
  local status=""
  for _ in {1..120}; do
    status="$(curl -s -o /dev/null -w '%{http_code}' "$base/api/me" || true)"
    [[ "$status" == 401 ]] && return 0
    [[ "$("${docker[@]}" inspect -f '{{.State.Running}}' "$container")" == true ]] || break
    sleep 0.5
  done
  echo "server failed readiness: $mode ($status)" >&2
  return 1
}

run_smoke() {
  local mode="$1" expected="$2"
  CODOXEAR_SMOKE_SESSION="$browser_session" CODOXEAR_SMOKE_ATTEMPTS=1 \
    "$repo_root/scripts/smoke_test.sh" "$base" "$password" 2>&1 | tee "$artifacts/$mode-smoke.txt"
  grep -Fx "$expected" "$artifacts/$mode-smoke.txt"
}

start_server normal
"${docker[@]}" exec "$container" python3 -m pytest -q tests/test_smoke_test_script.py \
  | tee "$artifacts/shell-tests.txt"
browser open "$base/" >/dev/null
browser fill '#pw' "$password" >/dev/null
browser click '#loginBtn' >/dev/null
browser wait 3500 >/dev/null
browser eval '(async () => {
  const response = await fetch("/api/sessions", {cache:"no-store"});
  const payload = await response.json();
  if (!response.ok || !payload.sessions?.length) throw new Error("missing live session fixture");
  return {sessions:payload.sessions.length};
})()' --json > "$artifacts/normal-api.json"

browser eval '(async () => {
  await navigator.serviceWorker.ready;
  const names = ["codoxear-api-v1", "codoxear-html-v1", "smoke-stale-canary"];
  for (const name of names) {
    const cache = await caches.open(name);
    await cache.put("/smoke-cache-probe", new Response("stale smoke profile"));
    if (!(await cache.match("/smoke-cache-probe"))) throw new Error("cache seed failed");
  }
  return {seededCaches:names,registeredWorkers:(await navigator.serviceWorker.getRegistrations()).length};
})()' --json | tee "$artifacts/cache-seed.json"
# Keep this same daemon/profile: a fresh browser would hide the regression.
run_smoke normal 'smoke test passed: initial load and reload rendered a session card'
browser open "$base/" >/dev/null
browser wait 3500 >/dev/null
browser eval '(async () => {
  const names = await caches.keys();
  if (names.includes("smoke-stale-canary")) throw new Error("stale canary cache survived the smoke check");
  for (const name of names) {
    if (await (await caches.open(name)).match("/smoke-cache-probe")) throw new Error("stale cache entry survived: " + name);
  }
  if (!document.querySelector("#sessions > .session")) throw new Error("session card missing after recovery");
  return "stale HTML/API caches cleared; live session card renders";
})()' --json | tee "$artifacts/cache-recovered.json"
browser close >/dev/null
"${docker[@]}" logs "$container" > "$artifacts/normal-server.log" 2>&1
"${docker[@]}" rm -f "$container" >/dev/null

start_server rest
run_smoke rest 'smoke test passed: rest mode is locked; app renders the rest screen'
browser open "$base/" >/dev/null
browser wait 3500 >/dev/null
browser eval '(async () => {
  const me = await (await fetch("/api/me", {cache:"no-store"})).json();
  const sessions = await fetch("/api/sessions", {cache:"no-store"});
  if (me.rest?.phase !== "closed" || sessions.status !== 423 || !document.querySelector(".restScreen")) throw new Error("rest fixture did not lock correctly");
  return {restPhase:me.rest.phase,sessionsStatus:sessions.status,restScreen:true};
})()' --json | tee "$artifacts/rest-api.json"
printf 'PASS: normal/cache recovery and locked-rest smoke paths; commit=%s artifacts=%s\n' "$commit" "$artifacts"
