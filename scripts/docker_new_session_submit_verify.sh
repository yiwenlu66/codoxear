#!/usr/bin/env bash
# Docker/browser proof for the New session dialog's submit shortcut: with a
# session name typed, Ctrl/Cmd+Enter starts the session from the name field and
# from the working-directory field, while a bare Enter starts nothing.
#
# The application comes from this checkout mounted read-only (with a freshly
# built browser bundle), runs under a container-only HOME, and launches against
# an offline stub agent through PI_BIN so no provider, credential, or host
# runtime is involved. The browser may only reach a loopback port that is not
# the live deployment's 8743.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
port="${CODOXEAR_SUBMIT_PORT:-19683}"
root="${CODOXEAR_SUBMIT_ROOT:-/tmp/codoxear-submit-${port}}"
name="codoxear-submit-${port}"
session="codoxear-submit-${port}"
image="${CODOXEAR_SUBMIT_IMAGE:-codoxear-sandbox:latest}"
password="docker-submit-password"
ws=/tmp/ws/submit-shortcut
[[ "$port" =~ ^[1-9][0-9]{0,4}$ && "$port" != 8743 && "$port" -le 65535 ]] || { echo 'invalid/non-isolated port' >&2; exit 2; }
[[ "$root" == /tmp/codoxear-submit-* && -z "${CODEXEAR_APP_DIR:-}${CODEX_WEB_APP_DIR:-}" ]] || { echo 'refusing non-temporary root/app-dir override' >&2; exit 2; }
command -v agent-browser >/dev/null || { echo 'agent-browser is required' >&2; exit 2; }
browser() { agent-browser --session "$session" "$@"; }
stop() { browser close >/dev/null 2>&1 || true; sudo docker rm -f "$name" >/dev/null 2>&1 || true; }
bundle() {
  npx --yes esbuild "$repo/codoxear/static/app.js" --bundle --minify --format=esm --outfile="$root/app.bundle.js" > "$root/artifacts/esbuild.log" 2>&1
}
prepare() {
  mkdir -p "$root/home/.local/share/codoxear" "$root/artifacts"
  # An idle, offline stub agent: the broker and the session registry are real,
  # the backend is not.
  cat > "$root/home/fake-agent" <<'AGENT'
#!/bin/sh
case "$1" in --help|-h|--version|-v) echo 'fake agent'; exit 0 ;; esac
while :; do printf 'AGENT:%s\n' "$PWD"; sleep 2; done
AGENT
  chmod 755 "$root/home/fake-agent"
  bundle
  sudo docker run -d --rm --name "$name" -p "127.0.0.1:${port}:${port}" \
    -e HOME=/home/tester -e CODEX_WEB_PASSWORD="$password" -e CODEX_WEB_HOST=0.0.0.0 -e CODEX_WEB_PORT="$port" \
    -e CODEX_WEB_DEFAULT_AGENT_BACKEND=pi -e PI_BIN=/home/tester/fake-agent \
    -e PYTHONPATH=/workspace -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$repo:/workspace:ro" -v "$root/home:/home/tester" \
    -v "$root/app.bundle.js:/workspace/codoxear/static/dist/app.bundle.js:ro" -w /workspace "$image" \
    bash -c "mkdir -p '$ws' && exec python3 -m codoxear.server" > "$root/artifacts/container-id.txt"
  for _ in $(seq 1 60); do
    [[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/api/me" || true)" == 401 ]] && break
    sleep 0.5
  done
  [[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/api/me")" == 401 ]]
  printf 'ready: http://127.0.0.1:%s/\nverify: %s verify\n' "$port" "$0"
}
verify() {
  trap 'sudo docker logs "$name" > "$root/artifacts/server.log" 2>&1 || true; stop' EXIT
  bundle # always regenerate from the edited source, never a stale tracked bundle
  local a="$root/artifacts"
  evalv() { browser eval "$1" --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["result"])'; }
  wait_js() {
    local condition="$1"
    for _ in $(seq 1 120); do
      [[ "$(evalv "$condition")" != True ]] || return 0
      sleep 0.25
    done
    echo "timed out: $condition" >&2
    return 1
  }
  dialog_open() { evalv 'document.getElementById("newSessionViewer").style.display !== "none"'; }
  browser open "http://127.0.0.1:$port/" >/dev/null
  browser fill '#pw' "$password" >/dev/null
  browser click '#loginBtn' >/dev/null
  wait_js 'Boolean(document.getElementById("newBtn"))'
  # Record every launch request the page makes without altering it: the server
  # and broker below are real.
  browser eval 'window.__submits=[]; window.__nativeFetch=window.fetch.bind(window); window.fetch=async function(u,o){const url=String(u&&u.url?u.url:u);if(url.endsWith("/api/sessions")&&o&&String(o.method||"").toUpperCase()==="POST"){let body=null;try{body=JSON.parse(o.body)}catch(_){body=String(o.body||"")}window.__submits.push(body)}return window.__nativeFetch(u,o)}; true' >/dev/null
  browser set viewport 1280 1000 >/dev/null

  # 1. A bare Enter in the name field is still just typing: nothing starts.
  browser click '#newBtn' >/dev/null
  wait_js 'document.getElementById("newSessionViewer").style.display !== "none"'
  browser fill '#newSessionCwdInput' "$ws" >/dev/null
  browser fill '#newSessionNameInput' 'plain-enter-does-nothing' >/dev/null
  browser eval 'document.getElementById("newSessionTmuxToggle").checked=false; true' >/dev/null
  browser focus '#newSessionNameInput' >/dev/null
  browser press Enter >/dev/null
  browser wait 1200 >/dev/null
  browser screenshot "$a/step01-plain-enter.png" >/dev/null
  browser eval '({open:document.getElementById("newSessionViewer").style.display!=="none",submits:window.__submits.length,name:document.getElementById("newSessionNameInput").value})' --json > "$a/step01-plain-enter.json"
  [[ "$(dialog_open)" == True ]] || { echo 'a bare Enter started or closed the dialog' >&2; return 1; }
  [[ "$(evalv 'window.__submits.length')" == 0 ]] || { echo 'a bare Enter sent a launch request' >&2; return 1; }

  # 2. Ctrl+Enter in the same field starts the session and closes the dialog.
  browser fill '#newSessionNameInput' 'ctrl-enter-session' >/dev/null
  browser focus '#newSessionNameInput' >/dev/null
  browser press Control+Enter >/dev/null
  wait_js 'window.__submits.length === 1'
  wait_js 'document.getElementById("newSessionViewer").style.display === "none"'
  browser wait 800 >/dev/null
  browser eval '({submits:window.__submits,dialog:document.getElementById("newSessionViewer").style.display,lastLaunch:localStorage.getItem("codoxear.lastLaunch"),toast:(document.getElementById("toast")||{}).textContent||""})' --json > "$a/step02-ctrl-enter.json"
  [[ "$(evalv 'window.__submits[0] && window.__submits[0].cwd')" == "$ws" ]] || { echo 'ctrl+Enter launched the wrong cwd' >&2; return 1; }
  [[ "$(evalv 'Boolean(localStorage.getItem("codoxear.lastLaunch"))')" == True ]] || { echo 'ctrl+Enter did not complete a launch' >&2; return 1; }

  # 3. Cmd (Meta)+Enter from the working-directory field does the same.
  browser click '#newBtn' >/dev/null
  wait_js 'document.getElementById("newSessionViewer").style.display !== "none"'
  browser fill '#newSessionCwdInput' "$ws" >/dev/null
  browser fill '#newSessionNameInput' 'meta-enter-session' >/dev/null
  browser eval 'document.getElementById("newSessionTmuxToggle").checked=false; true' >/dev/null
  browser focus '#newSessionCwdInput' >/dev/null
  browser press Meta+Enter >/dev/null
  wait_js 'window.__submits.length === 2'
  wait_js 'document.getElementById("newSessionViewer").style.display === "none"'
  browser screenshot "$a/step03-meta-enter.png" >/dev/null
  browser eval '({submits:window.__submits,dialog:document.getElementById("newSessionViewer").style.display})' --json > "$a/step03-meta-enter.json"

  # 4. The typed names reached the real launch pipeline, not just the client.
  for want in ctrl-enter-session meta-enter-session; do
    found=False
    for _ in $(seq 1 120); do
      found="$(evalv "(async()=>{const d=await (await window.__nativeFetch('/api/sessions')).json();return (d.sessions||[]).some(s=>String(s.alias||'')==='$want')})()")"
      [[ "$found" == True ]] && break
      sleep 0.5
    done
    [[ "$found" == True ]] || { echo "session named $want never appeared in the listing" >&2; return 1; }
    evalv "(async()=>{const d=await (await window.__nativeFetch('/api/sessions')).json();const row=(d.sessions||[]).find(s=>String(s.alias||'')==='$want');return JSON.stringify(row)})()" > "$a/session-$want.json"
  done
  python3 - "$a" <<'PY'
import json, pathlib, sys
a = pathlib.Path(sys.argv[1])
plain = json.loads((a / 'step01-plain-enter.json').read_text())['data']['result']
ctrl = json.loads((a / 'step02-ctrl-enter.json').read_text())['data']['result']
meta = json.loads((a / 'step03-meta-enter.json').read_text())['data']['result']
checks = {
  'plain-enter-keeps-dialog-open': plain['open'] is True,
  'plain-enter-sends-no-request': plain['submits'] == 0,
  'plain-enter-keeps-typed-name': plain['name'] == 'plain-enter-does-nothing',
  'ctrl-enter-sends-one-request': len(ctrl['submits']) == 1,
  'ctrl-enter-request-carries-cwd': ctrl['submits'][0].get('cwd', '').endswith('/submit-shortcut'),
  'ctrl-enter-closes-dialog': ctrl['dialog'] == 'none',
  'ctrl-enter-records-launch': bool(ctrl['lastLaunch']),
  'meta-enter-sends-second-request': len(meta['submits']) == 2,
  'meta-enter-closes-dialog': meta['dialog'] == 'none',
}
report = {'checks': checks, 'passed': all(checks.values()),
          'evidence': {'plain': plain, 'ctrl': ctrl, 'meta': meta},
          'residualRisks': ['Synthetic Chromium key events: Meta+Enter stands in for a macOS Cmd+Enter; '
                            'the handler reads event.metaKey, not the platform.']}
(a / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
print(json.dumps(report, indent=2, ensure_ascii=False))
assert report['passed'], 'browser contract failed'
PY
  printf 'artifacts: %s\n' "$a"
}
case "${1:-}" in
  prepare) prepare;;
  verify) verify;;
  stop) stop;;
  *) echo "Usage: $0 {prepare|verify|stop}"; exit 2;;
esac
