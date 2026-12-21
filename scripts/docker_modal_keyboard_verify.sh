#!/usr/bin/env bash
# Docker/browser proof for the modal-dialog keyboard contract:
#   1. the Edit conversation (session info / rename) dialog saves on
#      Ctrl/Cmd+Enter from whichever field holds the caret, and an unmodified
#      Enter saves nothing;
#   2. a single Escape never exits any modal dialog — the dialog stays open
#      with its draft, the app stays inert, and only the dialog's own close or
#      cancel control (or the backdrop) closes it. Transient dropdown menus
#      inside a dialog still close on Escape.
#
# The application comes from this checkout mounted read-only (with a freshly
# built browser bundle), runs under a container-only HOME, and launches against
# an offline stub agent through PI_BIN so no provider, credential, or host
# runtime is involved. The browser may only reach a loopback port that is not
# the live deployment's 8743.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
port="${CODOXEAR_MODAL_PORT:-19684}"
root="${CODOXEAR_MODAL_ROOT:-/tmp/codoxear-modal-${port}}"
name="codoxear-modal-${port}"
session="codoxear-modal-${port}"
image="${CODOXEAR_MODAL_IMAGE:-codoxear-sandbox:latest}"
password="docker-modal-password"
ws=/tmp/ws/modal-keys
[[ "$port" =~ ^[1-9][0-9]{0,4}$ && "$port" != 8743 && "$port" -le 65535 ]] || { echo 'invalid/non-isolated port' >&2; exit 2; }
[[ "$root" == /tmp/codoxear-modal-* && -z "${CODEXEAR_APP_DIR:-}${CODEX_WEB_APP_DIR:-}" ]] || { echo 'refusing non-temporary root/app-dir override' >&2; exit 2; }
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
  local cookies="$a/cookies.txt"
  evalv() { browser eval "$1" --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["result"])'; }
  # JSON form for artifacts the python report step parses (evalv prints the
  # Python repr, which is what the bash boolean checks compare against).
  evaljson() { browser eval "$1" --json | python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin)["data"]["result"]))'; }
  wait_js() {
    local condition="$1"
    for _ in $(seq 1 120); do
      [[ "$(evalv "$condition")" != True ]] || return 0
      sleep 0.25
    done
    echo "timed out: $condition" >&2
    return 1
  }
  # Snapshot every dialog's visibility into one JSON artifact for the report.
  snapshot() { evaljson "(() => {
    const visible = (id) => getComputedStyle(document.getElementById(id)).display !== 'none';
    return {
      edit: document.getElementById('editViewer').open,
      settings: document.getElementById('settingsViewer').open,
      help: visible('helpViewer'),
      details: visible('diagViewer'),
      newSession: visible('newSessionViewer'),
      fileViewer: visible('fileViewer'),
      confirm: visible('appConfirm'),
      inert: document.querySelector('.app').inert === true,
      modelMenu: document.getElementById('newSessionModelInput').getAttribute('aria-expanded') === 'true',
      editName: document.getElementById('editNameInput').value,
      url: location.pathname + location.hash,
    };
  })()"; }
  session_alias() {
    curl -fsS -b "$cookies" "http://127.0.0.1:$port/api/sessions" | python3 -c 'import json,sys; rows=json.load(sys.stdin)["sessions"]; row=next((r for r in rows if r["session_id"]==sys.argv[1]), None); print("" if row is None else str(row.get("alias") or ""))' "$1"
  }
  session_id() {
    curl -fsS -b "$cookies" "http://127.0.0.1:$port/api/sessions" | python3 -c 'import json,sys; rows=json.load(sys.stdin)["sessions"]; row=next((r for r in rows if str(r.get("alias") or "")==sys.argv[1]), None); print("" if row is None else row["session_id"])' "$1"
  }

  browser open "http://127.0.0.1:$port/" >/dev/null
  browser fill '#pw' "$password" >/dev/null
  browser click '#loginBtn' >/dev/null
  wait_js 'Boolean(document.getElementById("newBtn"))'
  browser set viewport 1280 1000 >/dev/null
  # The server-side truth for the rename lives behind the same cookie the
  # browser holds; curl gets its own copy so the check never reads a cache.
  curl -fsS -c "$cookies" -H 'Content-Type: application/json' \
    -d "{\"password\":\"$password\"}" "http://127.0.0.1:$port/api/login" > "$a/api-login.json"

  # --- 1. New session dialog: Escape closes its dropdown, never the dialog ---
  browser click '#newBtn' >/dev/null
  wait_js 'getComputedStyle(document.getElementById("newSessionViewer")).display !== "none"'
  browser click '#newSessionModelInput' >/dev/null
  wait_js 'document.getElementById("newSessionModelInput").getAttribute("aria-expanded") === "true"'
  browser press Escape >/dev/null
  wait_js 'document.getElementById("newSessionModelInput").getAttribute("aria-expanded") === "false"'
  browser press Escape >/dev/null
  browser wait 300 >/dev/null
  snapshot > "$a/step01-new-session-escape.json"
  [[ "$(evalv 'getComputedStyle(document.getElementById("newSessionViewer")).display !== "none" && document.getElementById("newSessionModelInput").getAttribute("aria-expanded") === "false"')" == True ]] \
    || { echo 'Escape closed the New session dialog or left its model menu open' >&2; return 1; }

  # --- 2. Launch one real session through the same dialog ---------------------
  browser fill '#newSessionCwdInput' "$ws" >/dev/null
  browser fill '#newSessionNameInput' 'modal-keys' >/dev/null
  browser eval 'document.getElementById("newSessionTmuxToggle").checked=false; true' >/dev/null
  browser focus '#newSessionNameInput' >/dev/null
  browser press Control+Enter >/dev/null
  wait_js 'getComputedStyle(document.getElementById("newSessionViewer")).display === "none"'
  sid=""
  for _ in $(seq 1 120); do
    sid="$(session_id modal-keys)"
    [[ -n "$sid" ]] && break
    sleep 0.5
  done
  [[ -n "$sid" ]] || { echo 'the launched session never appeared in /api/sessions' >&2; return 1; }
  wait_js "Boolean(document.querySelector('.session[data-session-id=\"$sid\"]'))"
  browser eval "document.querySelector('.session[data-session-id=\"$sid\"] .titleText').click(); true" >/dev/null
  wait_js 'document.getElementById("diagBtn").disabled === false' || { echo 'selecting the session never enabled the topbar actions' >&2; return 1; }

  # --- 3. Edit conversation: Enter saves nothing, Escape closes nothing ------
  browser eval "(()=>{const c=document.querySelector('.session[data-session-id=\"$sid\"]');c.querySelector('[aria-label=\"Edit conversation\"]').click();return true})()" >/dev/null
  wait_js 'document.getElementById("editViewer").open'
  browser fill '#editNameInput' 'modal-keys-renamed' >/dev/null
  browser focus '#editNameInput' >/dev/null
  browser press Enter >/dev/null
  browser wait 300 >/dev/null
  snapshot > "$a/step03-bare-enter.json"
  [[ "$(evalv 'document.getElementById("editViewer").open')" == True ]] || { echo 'a bare Enter closed the edit dialog' >&2; return 1; }
  [[ "$(session_alias "$sid")" == "modal-keys" ]] || { echo 'a bare Enter saved the edit dialog' >&2; return 1; }
  browser press Escape >/dev/null
  browser wait 300 >/dev/null
  snapshot > "$a/step04-escape.json"
  [[ "$(evalv 'document.getElementById("editViewer").open && document.getElementById("editNameInput").value === "modal-keys-renamed" && document.querySelector(".app").inert === true')" == True ]] \
    || { echo 'a single Escape closed the edit dialog, dropped the draft, or released the modal isolation' >&2; return 1; }
  browser press Escape >/dev/null
  browser wait 300 >/dev/null
  [[ "$(evalv 'document.getElementById("editViewer").open')" == True ]] || { echo 'a second Escape closed the edit dialog' >&2; return 1; }

  # --- 4. Ctrl+Enter saves from the name field --------------------------------
  browser focus '#editNameInput' >/dev/null
  browser press Control+Enter >/dev/null
  wait_js 'document.getElementById("editViewer").open === false'
  browser wait 400 >/dev/null
  snapshot > "$a/step05-ctrl-enter.json"
  [[ "$(session_alias "$sid")" == "modal-keys-renamed" ]] || { echo 'Ctrl+Enter did not rename the session' >&2; return 1; }
  evalv "document.querySelector('.session[data-session-id=\"$sid\"] .titleText').textContent" > "$a/step05-sidebar-title.txt"

  # --- 5. Cmd (Meta)+Enter saves from another control in the dialog -----------
  browser eval "(()=>{const c=document.querySelector('.session[data-session-id=\"$sid\"]');c.querySelector('[aria-label=\"Edit conversation\"]').click();return true})()" >/dev/null
  wait_js 'document.getElementById("editViewer").open'
  browser fill '#editNameInput' 'modal-keys-meta' >/dev/null
  browser focus '#editDependencyBtn' >/dev/null
  browser press Meta+Enter >/dev/null
  wait_js 'document.getElementById("editViewer").open === false'
  browser wait 400 >/dev/null
  snapshot > "$a/step06-meta-enter.json"
  [[ "$(session_alias "$sid")" == "modal-keys-meta" ]] || { echo 'Meta+Enter did not rename the session' >&2; return 1; }

  # --- 6. Settings dialog: Escape keeps it open -------------------------------
  browser click '#settingsBtnSide' >/dev/null
  wait_js 'document.getElementById("settingsViewer").open'
  browser press Escape >/dev/null
  browser wait 300 >/dev/null
  snapshot > "$a/step07-settings-escape.json"
  [[ "$(evalv 'document.getElementById("settingsViewer").open && document.querySelector(".app").inert === true')" == True ]] \
    || { echo 'Escape closed the Settings dialog' >&2; return 1; }
  browser click '#settingsCloseBtn' >/dev/null
  wait_js 'document.getElementById("settingsViewer").open === false'

  # --- 7. Help dialog: Escape keeps it open -----------------------------------
  browser click '#helpBtnSide' >/dev/null
  wait_js 'getComputedStyle(document.getElementById("helpViewer")).display !== "none"'
  browser press Escape >/dev/null
  browser wait 300 >/dev/null
  snapshot > "$a/step08-help-escape.json"
  [[ "$(evalv 'getComputedStyle(document.getElementById("helpViewer")).display !== "none"')" == True ]] || { echo 'Escape closed the Help dialog' >&2; return 1; }
  browser click '#helpCloseBtn' >/dev/null
  wait_js 'getComputedStyle(document.getElementById("helpViewer")).display === "none"'

  # --- 8. Details dialog: Escape keeps it open --------------------------------
  browser click '#diagBtn' >/dev/null
  wait_js 'getComputedStyle(document.getElementById("diagViewer")).display !== "none"'
  browser press Escape >/dev/null
  browser wait 300 >/dev/null
  snapshot > "$a/step09-details-escape.json"
  [[ "$(evalv 'getComputedStyle(document.getElementById("diagViewer")).display !== "none"')" == True ]] || { echo 'Escape closed the Details dialog' >&2; return 1; }
  browser click '#diagCloseBtn' >/dev/null
  wait_js 'getComputedStyle(document.getElementById("diagViewer")).display === "none"'

  # --- 9. Confirmation dialog: Escape keeps it open ----------------------------
  browser eval "(()=>{const c=document.querySelector('.session[data-session-id=\"$sid\"]');c.querySelector('[aria-label=\"Delete session\"]').click();return true})()" >/dev/null
  wait_js 'getComputedStyle(document.getElementById("appConfirm")).display !== "none"'
  browser press Escape >/dev/null
  browser wait 300 >/dev/null
  snapshot > "$a/step10-confirm-escape.json"
  [[ "$(evalv 'getComputedStyle(document.getElementById("appConfirm")).display !== "none"')" == True ]] || { echo 'Escape closed the confirmation dialog' >&2; return 1; }
  browser click '#appConfirmCancelBtn' >/dev/null
  wait_js 'getComputedStyle(document.getElementById("appConfirm")).display === "none"'
  [[ "$(session_alias "$sid")" == "modal-keys-meta" ]] || { echo 'cancelling the confirmation still touched the session' >&2; return 1; }

  # --- 10. File viewer: Escape keeps it open -----------------------------------
  browser click '#fileBtn' >/dev/null
  wait_js 'getComputedStyle(document.getElementById("fileViewer")).display !== "none"'
  browser press Escape >/dev/null
  browser wait 300 >/dev/null
  snapshot > "$a/step11-file-viewer-escape.json"
  [[ "$(evalv 'getComputedStyle(document.getElementById("fileViewer")).display !== "none"')" == True ]] || { echo 'Escape closed the file viewer' >&2; return 1; }
  browser click '#fileCloseBtn' >/dev/null
  wait_js 'getComputedStyle(document.getElementById("fileViewer")).display === "none"'
  snapshot > "$a/step12-all-closed.json"
  [[ "$(evalv 'document.querySelector(".app").inert === false')" == True ]] || { echo 'the app stayed inert after every dialog closed' >&2; return 1; }

  python3 - "$a" <<'PY'
import json, pathlib, sys
a = pathlib.Path(sys.argv[1])
def load(name):
    return json.loads((a / name).read_text())
new_escape = load('step01-new-session-escape.json')
bare_enter = load('step03-bare-enter.json')
escape = load('step04-escape.json')
ctrl = load('step05-ctrl-enter.json')
meta = load('step06-meta-enter.json')
settings = load('step07-settings-escape.json')
help_ = load('step08-help-escape.json')
details = load('step09-details-escape.json')
confirm = load('step10-confirm-escape.json')
file_viewer = load('step11-file-viewer-escape.json')
closed = load('step12-all-closed.json')
sidebar_title = (a / 'step05-sidebar-title.txt').read_text().strip()
checks = {
  'new-session-escape-closes-its-dropdown': new_escape['newSession'] and not new_escape['modelMenu'],
  'new-session-escape-keeps-the-dialog': new_escape['newSession'],
  'bare-enter-keeps-edit-dialog-open': bare_enter['edit'],
  'bare-enter-keeps-its-draft': bare_enter['editName'] == 'modal-keys-renamed',
  'escape-keeps-edit-dialog-open': escape['edit'],
  'escape-keeps-the-edit-draft': escape['editName'] == 'modal-keys-renamed',
  'escape-keeps-the-app-isolated': escape['inert'],
  'ctrl-enter-closes-edit-dialog': not ctrl['edit'],
  'ctrl-enter-releases-isolation': not ctrl['inert'],
  'sidebar-shows-the-rename': sidebar_title == 'modal-keys-renamed',
  'meta-enter-closes-edit-dialog': not meta['edit'],
  'escape-keeps-settings-open': settings['settings'],
  'escape-keeps-help-open': help_['help'],
  'escape-keeps-details-open': details['details'],
  'escape-keeps-confirm-open': confirm['confirm'],
  'escape-keeps-file-viewer-open': file_viewer['fileViewer'],
  'all-closed-releases-isolation': closed['inert'] is False,
}
report = {'checks': checks, 'passed': all(checks.values()),
          'evidence': {'newEscape': new_escape, 'bareEnter': bare_enter, 'escape': escape,
                       'ctrlEnter': ctrl, 'metaEnter': meta, 'settings': settings,
                       'help': help_, 'details': details, 'confirm': confirm,
                       'fileViewer': file_viewer, 'closed': closed,
                       'sidebarTitle': sidebar_title},
          'residualRisks': ['Synthetic Chromium key events: Meta+Enter stands in for a macOS Cmd+Enter; '
                            'the handler reads event.metaKey, not the platform. The image viewer dialog is '
                            'covered by its own VM suite and scripts/docker_image_viewer_verify.sh.']}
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
