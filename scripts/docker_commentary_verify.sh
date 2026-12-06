#!/usr/bin/env bash
# Docker-isolated behavioral verification for commentary hiding and restate.
#
# Builds the app at one commit (default HEAD), creates a throwaway container
# HOME with a Pi session whose transcript is a fixture with commentary rows and
# final answers, then drives the real UI through the host's Playwright Chromium
# via agent-browser: the rail toggle, a stub expand, a search reveal inside
# hidden commentary, and the restate send (prompt block, quoted request, draft
# left alone). The transcript API's last-user route is checked directly too.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/docker_commentary_verify.sh [commit]

Environment:
  CODOXEAR_VERIFY_PORT       Loopback port (default: 19644; never 8743)
  CODOXEAR_VERIFY_IMAGE      Image tag (default: codoxear-commentary:<commit>)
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
port="${CODOXEAR_VERIFY_PORT:-19644}"
password="${CODOXEAR_VERIFY_PASSWORD:-docker-verify-password}"
image="${CODOXEAR_VERIFY_IMAGE:-codoxear-commentary:${short_commit}}"
container="codoxear-commentary-${short_commit}-${port}"
root="$(mktemp -d /tmp/codoxear-commentary.XXXXXX)"
artifacts="$(mktemp -d /tmp/codoxear-commentary-results.XXXXXX)"
home_dir="$root/home"
browser_session="codoxear-commentary-${short_commit}-$$"
readonly root artifacts home_dir browser_session
readonly -a docker=(sudo docker)

if [[ "$port" == "8743" ]]; then
  echo "refusing live Codoxear port 8743" >&2
  exit 2
fi
if [[ ! -r "$HOME/.pi/agent/models.json" || ! -r "$HOME/.pi/agent/auth.json" || ! -r "$HOME/.pi/agent/settings.json" ]]; then
  echo "Pi config is incomplete under $HOME/.pi/agent" >&2
  exit 2
fi
if ! command -v agent-browser >/dev/null; then
  echo "agent-browser is required" >&2
  exit 2
fi

browser() {
  AGENT_BROWSER_SESSION="$browser_session" agent-browser "$@"
}

cleanup() {
  browser close >/dev/null 2>&1 || true
  "${docker[@]}" rm -f "$container" >/dev/null 2>&1 || true
  rm -rf "$root"
}
trap cleanup EXIT

fail() {
  echo "FAIL: $*" >&2
  "${docker[@]}" logs "$container" > "$artifacts/server.log" 2>&1 || true
  echo "artifacts: $artifacts" >&2
  exit 1
}

copy_pi_config() {
  umask 077
  mkdir -p "$home_dir/.pi/agent" "$home_dir/.local/share"
  local name
  for name in models.json models-store.json auth.json settings.json trust.json anthropic-context-management.json; do
    if [[ -r "$HOME/.pi/agent/$name" ]]; then
      install -m 600 "$HOME/.pi/agent/$name" "$home_dir/.pi/agent/$name"
    fi
  done
}

wait_for_server() {
  local url="http://127.0.0.1:${port}/api/me"
  local code
  for _ in $(seq 1 120); do
    code="$(curl -sS -o /dev/null -w '%{http_code}' "$url" 2>/dev/null || true)"
    if [[ "$code" == "401" ]]; then
      return 0
    fi
    sleep 1
  done
  echo "container server did not become reachable at $url" >&2
  return 1
}

copy_pi_config false

build_context="$root/build-context"
mkdir -p "$build_context"
git -C "$repo_root" archive --format=tar "$target_commit" | tar -x -C "$build_context"
mkdir -p "$build_context/docker"
install -m 644 "$repo_root/docker/verify.Dockerfile" "$build_context/docker/verify.Dockerfile"

# The browser loads the tracked bundle; rebuild it from this commit's sources so
# the verifier exercises the code under test rather than an earlier release.
if ! (
  cd "$build_context"
  npx --yes esbuild codoxear/static/app.js --bundle --format=esm \
    --outfile=codoxear/static/dist/app.bundle.js --log-level=warning
) > "$artifacts/bundle-build.log" 2>&1; then
  fail "bundle rebuild failed; see $artifacts/bundle-build.log"
fi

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
      --session-id commentary-verify -p "Initialize fixture session." \
      >"$HOME/pi-bootstrap.log" 2>&1 || true
    session_log="$(find "$HOME/.pi/agent/sessions" -type f -name "*commentary-verify.jsonl" -print -quit)"
    test -n "$session_log"
    python3 - "$session_log" <<'"'"'PY'"'"'
import json
import sys
from datetime import datetime, timedelta, timezone

path = sys.argv[1]
rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
last_id = rows[-1].get("id") if rows else None
base = datetime(2026, 1, 2, 10, 0, tzinfo=timezone.utc)


def append(role, text, stop_reason, minutes, ident):
    global last_id
    message = {"role": role, "stopReason": stop_reason, "content": [{"type": "text", "text": text}]}
    if role == "assistant":
        # The Pi TUI sums usage from every assistant message it replays; a row
        # without it crashes the footer before the broker can bind.
        message.update({
            "provider": "fixture",
            "model": "fixture",
            "usage": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "cost": {"total": 0}},
        })
    row = {
        "type": "message",
        "id": ident,
        "parentId": last_id,
        "timestamp": (base + timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z"),
        "message": message,
    }
    rows.append(row)
    last_id = ident


append("user", "the tail page fetches are slow once the log passes 200 MB. make them fast.", None, 0, "fx-u1")
append("assistant", "Start by finding where the tail window is read, then compare a positioned read.", "toolUse", 1, "fx-c1")
append("assistant", "It re-decodes the last 64 KB block per event; the cache went stale on append.", "toolUse", 2, "fx-c2")
append("assistant", "Result: tail paging is one positioned scan per page. p95 first paint 1.9 s to 140 ms.", "stop", 3, "fx-f1")
append("user", "and does that hold for the pi log path too?", None, 4, "fx-u2")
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
  ' > "$artifacts/container-id.txt" || fail "container start failed"

wait_for_server || fail "server readiness check failed"

cookie="$root/cookies.txt"
curl -fsS -c "$cookie" -H 'Content-Type: application/json' \
  --data "{\"password\":\"${password}\"}" "http://127.0.0.1:${port}/api/login" > "$artifacts/login.json"

session_id=""
for _ in $(seq 1 60); do
  curl -sS -b "$cookie" "http://127.0.0.1:${port}/api/sessions" > "$artifacts/sessions.json" || true
  session_id="$(python3 - "$artifacts/sessions.json" <<'PY'
import json
import sys

try:
    payload = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    print("")
    raise SystemExit(0)
for row in payload.get("sessions") or []:
    if isinstance(row, dict) and row.get("agent_backend") == "pi" and not row.get("external"):
        print(row.get("session_id") or row.get("id") or "")
        break
PY
)"
  [[ -n "$session_id" ]] && break
  sleep 1
done
[[ -n "$session_id" ]] || fail "no Pi session was discovered"

# The transcript API answers from the log, independent of what the browser shows.
curl -sS -b "$cookie" \
  "http://127.0.0.1:${port}/api/sessions/${session_id}/messages/last-user?skip_prefix=%E2%86%BA%20Restating" \
  > "$artifacts/last-user.json" || fail "last-user request failed"

browser open "http://127.0.0.1:${port}/" > "$artifacts/browser-open.txt" 2>&1 || fail "browser could not open app"
browser fill '#pw' "$password" > "$artifacts/fill.txt" 2>&1 || fail "login field missing"
browser click '#loginBtn' > "$artifacts/click-login.txt" 2>&1 || fail "login button missing"
browser wait 3500 > "$artifacts/wait-login.txt" 2>&1 || fail "page did not settle after login"
browser screenshot "$artifacts/after-login.png" > "$artifacts/screenshot-after-login.txt" 2>&1 || true
browser eval '(() => ({
  url: location.href,
  bootstrapped: window.__codoxearAppBootstrapped === true,
  loadError: window.__codoxearLoadError || null,
  hasSessions: Boolean(document.querySelector("#sessions")),
  sessionCards: document.querySelectorAll("#sessions .session").length,
  bodyText: String(document.body && document.body.innerText || "").slice(0, 400),
}))()' --json > "$artifacts/after-login.json" 2>&1 || true
browser wait '.session' > "$artifacts/wait-card.txt" 2>&1 || fail "session card never rendered"
browser click '.session' > "$artifacts/click-session.txt" 2>&1 || fail "session card missing"
browser wait '#chatInner .msg-row' > "$artifacts/wait-session.txt" 2>&1 || fail "transcript never rendered"
browser wait 1200 > "$artifacts/wait-session-settle.txt" 2>&1 || true

# 1. Default: hidden. The filter starts in the state that solves a long thread.
browser eval '(() => {
  const rows = () => Array.from(document.querySelectorAll("#chatInner .msg-row"));
  const byClass = (name) => rows().filter((row) => row.dataset.messageClass === name);
  const visible = (row) => getComputedStyle(row).display !== "none";
  const stubs = Array.from(document.querySelectorAll("#chatInner .commentary-stub"));
  return {
    total: rows().length,
    userRows: document.querySelectorAll("#chatInner .msg-row.user").length,
    commentary: byClass("commentary").length,
    finals: byClass("final_response").length,
    commentaryVisible: byClass("commentary").filter(visible).length,
    finalsVisible: byClass("final_response").filter(visible).length,
    stubs: stubs.length,
    stubText: stubs.map((stub) => stub.textContent.replace(/\s+/g, " ").trim()),
    mode: document.documentElement.dataset.commentary || "",
    pressed: document.querySelector("#commentaryBtn").getAttribute("aria-pressed"),
    glyphExpand: getComputedStyle(document.querySelector("#commentaryBtn .commentaryExpand")).display,
    glyphCollapse: getComputedStyle(document.querySelector("#commentaryBtn .commentaryCollapse")).display,
  };
})()' --json > "$artifacts/report-default.json" 2>&1 || fail "default-state eval failed"

# 2. Alt+C shows every row.
browser press "Alt+c" > "$artifacts/press-alt-c.txt" 2>&1 || fail "Alt+C failed"
browser wait 600 > "$artifacts/wait-shown.txt" 2>&1 || true
browser eval '(() => {
  const rows = () => Array.from(document.querySelectorAll("#chatInner .msg-row"));
  const byClass = (name) => rows().filter((row) => row.dataset.messageClass === name);
  const visible = (row) => getComputedStyle(row).display !== "none";
  return {
    commentaryVisible: byClass("commentary").filter(visible).length,
    stubs: document.querySelectorAll("#chatInner .commentary-stub").length,
    mode: document.documentElement.dataset.commentary || "",
    pressed: document.querySelector("#commentaryBtn").getAttribute("aria-pressed"),
    glyphExpand: getComputedStyle(document.querySelector("#commentaryBtn .commentaryExpand")).display,
    glyphCollapse: getComputedStyle(document.querySelector("#commentaryBtn .commentaryCollapse")).display,
  };
})()' --json > "$artifacts/report-shown.json" 2>&1 || fail "shown-state eval failed"

# 3. Alt+C hides again.
browser press "Alt+c" > "$artifacts/press-alt-c-2.txt" 2>&1 || fail "Alt+C restore failed"
browser wait 400 > "$artifacts/wait-hidden.txt" 2>&1 || true
browser eval '(() => {
  const rows = Array.from(document.querySelectorAll("#chatInner .msg-row"));
  const visible = (row) => getComputedStyle(row).display !== "none";
  return {
    commentaryVisible: rows.filter((row) => row.dataset.messageClass === "commentary" && visible(row)).length,
    stubs: document.querySelectorAll("#chatInner .commentary-stub").length,
    mode: document.documentElement.dataset.commentary || "",
  };
})()' --json > "$artifacts/report-hidden.json" 2>&1 || fail "hidden-state eval failed"

# 4. A stub expands its own run and stays as the way back.
browser click '#chatInner .commentary-stub >> nth=0' > "$artifacts/click-stub.txt" 2>&1 || fail "stub click failed"
browser wait 400 > "$artifacts/wait-expand.txt" 2>&1 || true
browser eval '(() => {
  const rows = Array.from(document.querySelectorAll("#chatInner .msg-row"));
  const visible = (row) => getComputedStyle(row).display !== "none";
  return {
    commentaryVisible: rows.filter((row) => row.dataset.messageClass === "commentary" && visible(row)).length,
    stubs: document.querySelectorAll("#chatInner .commentary-stub").length,
  };
})()' --json > "$artifacts/report-expanded.json" 2>&1 || fail "expand eval failed"

# 5. Restate stages a composer chip; nothing is sent and the draft survives.
browser fill '#msg' "and keep the docker verifier in the loop" > "$artifacts/fill-draft.txt" 2>&1 || fail "composer fill failed"
browser click '#restateBtn' > "$artifacts/click-restate.txt" 2>&1 || fail "restate button missing"
browser wait '.pcRestatePill:not([hidden])' > "$artifacts/wait-restate.txt" 2>&1 || fail "the restate chip never appeared"
browser wait 300 > "$artifacts/wait-restate-settle.txt" 2>&1 || true
browser eval '(() => {
  const pill = document.querySelector(".pcRestatePill");
  const rows = Array.from(document.querySelectorAll("#chatInner .msg-row.user"));
  return {
    userRows: rows.length,
    staged: Boolean(pill) && !pill.hidden,
    chipText: pill ? pill.textContent.replace(/\s+/g, " ").trim() : "",
    chipTitle: pill ? pill.title : "",
    draft: document.querySelector("#msg").value,
    armed: document.querySelector("#restateBtn").classList.contains("active"),
    chipGap: getComputedStyle(document.querySelector(".pcRestateLabel")).columnGap,
    chipDisplay: getComputedStyle(document.querySelector(".pcRestateLabel")).display,
  };
})()' --json > "$artifacts/report-staged.json" 2>&1 || fail "staged-state eval failed"
browser screenshot --full "$artifacts/staged-chip.png" > "$artifacts/screenshot-staged.txt" 2>&1 || true

# 6. Send: the message is the restate block, a rule, then the typed draft.
browser click '#sendBtn' > "$artifacts/click-send.txt" 2>&1 || fail "send click failed"
browser wait 2500 > "$artifacts/wait-sent.txt" 2>&1 || true
browser eval '(() => {
  const rows = Array.from(document.querySelectorAll("#chatInner .msg-row.user"));
  const texts = rows.map((row) => String(row.copyText || row.innerText || ""));
  const found = texts.filter((value) => value.indexOf("Restating my last request") >= 0);
  const pill = document.querySelector(".pcRestatePill");
  return {
    userRows: rows.length,
    restateRows: found.length,
    sentText: (found[0] || "").slice(0, 900),
    hasRuleAndDraft: (found[0] || "").includes("\n\n---\n\nand keep the docker verifier in the loop"),
    tail: (found[0] || "").slice(-140),
    ruleRendered: Boolean(document.querySelector("#chatInner .msg-row.user hr")),
    headingInRow: Boolean(document.querySelector("#chatInner .msg-row.user h1, #chatInner .msg-row.user h2")),
    chipHiddenAfterSend: Boolean(pill) && pill.hidden,
    draftAfterSend: document.querySelector("#msg").value,
  };
})()' --json > "$artifacts/report-sent.json" 2>&1 || fail "sent-state eval failed"

browser screenshot --full "$artifacts/commentary-verify.png" > "$artifacts/screenshot.txt" 2>&1 || true

# 6b. A staged block is content: the empty composer still sends it.
browser fill '#msg' "" > "$artifacts/fill-empty-draft.txt" 2>&1 || fail "clearing the draft failed"
browser click '#restateBtn' > "$artifacts/click-restate-2.txt" 2>&1 || fail "second restate click failed"
browser wait '.pcRestatePill:not([hidden])' > "$artifacts/wait-restate-2.txt" 2>&1 || fail "the restate chip never reappeared"
browser eval '(() => ({ draft: document.querySelector("#msg").value }))()' --json > "$artifacts/report-restaged.json" 2>&1 || fail "restaged eval failed"
browser click '#sendBtn' > "$artifacts/click-send-empty.txt" 2>&1 || fail "send with an empty draft failed"
browser wait 400 > "$artifacts/wait-send-choice.txt" 2>&1 || true
# The previous send may still hold its turn open, in which case the submit asks
# whether to send now or queue. Take "Send now": the point here is that an empty
# composer submits at all.
if browser is visible '#sendChoiceNow' >"$artifacts/is-send-choice.txt" 2>&1; then
  browser click '#sendChoiceNow' >>"$artifacts/is-send-choice.txt" 2>&1 || fail "send-now click failed"
fi
browser wait 2500 > "$artifacts/wait-sent-empty.txt" 2>&1 || true
browser eval '(() => {
  const rows = Array.from(document.querySelectorAll("#chatInner .msg-row.user"));
  const texts = rows.map((row) => String(row.copyText || row.innerText || ""));
  const found = texts.filter((value) => value.indexOf("Restating my last request") >= 0);
  const pill = document.querySelector(".pcRestatePill");
  return {
    restateRows: found.length,
    blockOnly: (found[1] || "").indexOf("\n---\n") === -1,
    secondText: (found[1] || "").slice(-80),
    chipHiddenAfterSend: Boolean(pill) && pill.hidden,
  };
})()' --json > "$artifacts/report-sent-empty.json" 2>&1 || fail "empty-send eval failed"

# 7. The phone layout: the same staged state at 390x844, where the composer tray
# shares one narrow row with the draft.
browser set viewport 390 844 > "$artifacts/set-viewport.txt" 2>&1 || fail "viewport change failed"
# The session is opened through the URL hash: on a phone the sidebar is an
# off-canvas drawer, so its card is not clickable without opening the drawer.
browser open "http://127.0.0.1:${port}/#${session_id}" > "$artifacts/open-phone.txt" 2>&1 || fail "phone open failed"
browser wait '#chatInner .msg-row' > "$artifacts/wait-phone-rows.txt" 2>&1 || fail "phone transcript never rendered"
browser screenshot --full "$artifacts/phone-before-restate.png" > "$artifacts/screenshot-phone-before.txt" 2>&1 || true
browser click '#restateBtn' > "$artifacts/click-phone-restate.txt" 2>&1 || fail "phone restate click failed"
browser wait '.pcRestatePill:not([hidden])' > "$artifacts/wait-phone-chip.txt" 2>&1 || fail "phone restate chip never appeared"
browser fill '#msg' "and keep the docker verifier in the loop" > "$artifacts/fill-phone-draft.txt" 2>&1 || fail "phone draft fill failed"
browser wait 400 > "$artifacts/wait-phone-settle.txt" 2>&1 || true
browser screenshot --full "$artifacts/phone.png" > "$artifacts/screenshot-phone.txt" 2>&1 || true
browser eval '(() => {
  const box = (selector) => {
    const node = document.querySelector(selector);
    if (!node) return null;
    const rect = node.getBoundingClientRect();
    return { top: Math.round(rect.top), bottom: Math.round(rect.bottom), height: Math.round(rect.height), width: Math.round(rect.width) };
  };
  const composer = document.querySelector(".composer");
  const form = document.querySelector(".composer form");
  const chip = document.querySelector(".pcRestatePill");
  const chipRect = chip ? chip.getBoundingClientRect() : null;
  const under = chipRect ? document.elementFromPoint(Math.round(chipRect.left) + 6, Math.round(chipRect.top) + 6) : null;
  return {
    appH: getComputedStyle(document.documentElement).getPropertyValue("--appH").trim(),
    heightMode: composer ? composer.dataset.height || "" : "",
    composer: box(".composer"),
    form: box(".composer form"),
    tray: box(".stagedAttachments"),
    chip: box(".pcRestatePill"),
    chatWrap: box(".chatWrap"),
    chat: box("#chat"),
    lastRow: box("#chatInner .msg-row:last-child"),
    composerBg: composer ? getComputedStyle(composer).backgroundColor : "",
    composerZ: composer ? getComputedStyle(composer).zIndex : "",
    composerPosition: composer ? getComputedStyle(composer).position : "",
    chatContain: getComputedStyle(document.querySelector(".chatWrap")).contain,
    chipGap: getComputedStyle(document.querySelector(".pcRestateLabel")).columnGap,
    // A gap is geometry, not characters: textContent can never show one.
    chipGlyphGap: (() => {
      const glyph = document.querySelector(".pcRestateGlyph");
      const text = document.querySelector(".pcRestateText");
      if (!glyph || !text) return null;
      return Math.round(text.getBoundingClientRect().left - glyph.getBoundingClientRect().right);
    })(),
    formOverflow: form ? getComputedStyle(form).overflow : "",
    overChip: under ? (typeof under.className === "string" ? under.className : under.tagName) : null,
  };
})()' --json > "$artifacts/report-phone.json" 2>&1 || fail "phone layout eval failed"

browser errors --json > "$artifacts/browser-errors.json" 2>&1 || true

python3 - "$artifacts" <<'PY'
import json
import sys
from pathlib import Path

artifacts = Path(sys.argv[1])


def browser_payload(name):
    raw = json.loads((artifacts / name).read_text(encoding="utf-8"))
    if raw.get("success") is not True or not isinstance(raw.get("data"), dict):
        raise SystemExit(f"{name}: unsuccessful agent-browser response: {raw!r}")
    return raw["data"].get("result")


def check(condition, message):
    if not condition:
        raise SystemExit(f"FAIL: {message}")


last_user = json.loads((artifacts / "last-user.json").read_text(encoding="utf-8"))
check(
    (last_user.get("message") or {}).get("text") == "and does that hold for the pi log path too?",
    f"last-user should return the newest human request, got {last_user!r}",
)

default = browser_payload("report-default.json")
check(default["commentary"] == 3, f"fixture should project 3 commentary rows, got {default['commentary']}")
check(default["finals"] == 2, f"fixture should project 2 final answers, got {default['finals']}")
check(default["commentaryVisible"] == 0, f"commentary is hidden by default, {default['commentaryVisible']} visible")
check(default["finalsVisible"] == 2, "final answers are never hidden")
check(default["stubs"] == 2, f"one stub per turn by default, got {default['stubs']}")
check(all("commentary" in text for text in default["stubText"]), f"stub text should name the count: {default['stubText']}")
check(all("Result" not in text for text in default["stubText"]), "stub text must not quote the final answer")
check(default["mode"] == "hidden", f"mode attribute should be hidden, got {default['mode']!r}")
check(default["pressed"] == "false", "the rail control reports unpressed while commentary is hidden")
check(default["glyphExpand"] != "none", "the hidden state advertises the expand action")
check(default["glyphCollapse"] == "none", "the collapse glyph is not shown while hidden")

phone = browser_payload("report-phone.json")
check(phone["chatWrap"]["bottom"] <= phone["composer"]["top"], f"the transcript ends where the composer begins: {phone['chatWrap']} vs {phone['composer']}")
check(phone["composerPosition"] == "relative", f"the composer owns a paint level, position {phone['composerPosition']!r}")
check(int(phone["composerZ"]) >= 2, f"the composer paints above the transcript, z-index {phone['composerZ']!r}")
check("paint" in phone["chatContain"], f"the transcript clips its own layers, contain {phone['chatContain']!r}")
check(phone["chip"]["top"] >= phone["composer"]["top"], f"the chip sits inside the composer: chip {phone['chip']} composer {phone['composer']}")
check(phone["chip"]["bottom"] <= phone["composer"]["bottom"], "the chip never hangs below the composer")
check(phone["tray"]["width"] <= phone["form"]["width"], f"the tray fits the composer row: {phone['tray']} vs {phone['form']}")
check(phone["chipGap"] != "0px", f"the chip's glyph and label have a gap, got {phone['chipGap']}")
check(phone["chipGlyphGap"] is not None and phone["chipGlyphGap"] >= 4, f"the glyph and its label are separated by a gap, measured {phone['chipGlyphGap']}px")
check(phone["overChip"] == "stagedAttachmentChip pcRestatePill", f"nothing paints over the chip, found {phone['overChip']!r}")
check(phone["heightMode"] == "normal", f"the composer is at its normal height, got {phone['heightMode']!r}")

shown = browser_payload("report-shown.json")
check(shown["commentaryVisible"] == 3, f"Alt+C shows every commentary row, {shown['commentaryVisible']} visible")
check(shown["stubs"] == 0, "no stubs exist while commentary is shown")
check(shown["mode"] == "shown", f"mode attribute should be shown, got {shown['mode']!r}")
check(shown["pressed"] == "true", "the rail control reports pressed while commentary is shown")
check(shown["glyphCollapse"] != "none", "the shown state advertises the collapse action")
check(shown["glyphExpand"] == "none", "the expand glyph is not shown while visible")

hidden = browser_payload("report-hidden.json")
check(hidden["commentaryVisible"] == 0, f"every commentary row collapses again, {hidden['commentaryVisible']} visible")
check(hidden["stubs"] == 2, f"one stub per turn, got {hidden['stubs']}")
check(hidden["mode"] == "hidden", f"mode attribute should be hidden, got {hidden['mode']!r}")

restaged = browser_payload("report-restaged.json")
check(restaged["draft"] == "", "the empty draft stays empty after staging")

sent_empty = browser_payload("report-sent-empty.json")
check(sent_empty["restateRows"] == 2, f"an empty composer sends the staged block alone, got {sent_empty['restateRows']} restate rows")
check(sent_empty["blockOnly"] is True, f"a block-only send carries no rule: {sent_empty['secondText']!r}")
check(sent_empty["chipHiddenAfterSend"] is True, "the chip is consumed by the block-only send")

expanded = browser_payload("report-expanded.json")
check(expanded["commentaryVisible"] >= 2, f"clicking a stub reveals its run, {expanded['commentaryVisible']} visible")
check(expanded["stubs"] == 2, "the stub stays as the run's control while expanded")

staged = browser_payload("report-staged.json")
check(staged["staged"] is True, "the restate chip appears above the composer")
check("Restate last request" in staged["chipText"], f"the chip names the action: {staged['chipText']!r}")
check("and does that hold" in staged["chipTitle"], f"the chip previews the quote: {staged['chipTitle']!r}")
check(staged["draft"] == "and keep the docker verifier in the loop", f"staging leaves the draft alone, got {staged['draft']!r}")
check(staged["armed"] is True, "the restate button shows the staged state")
check(staged["chipGap"] != "0px", f"the chip's glyph and label do not run together, gap {staged['chipGap']}")
# A flex item is blockified, so the declared inline-flex computes as flex.
check(staged["chipDisplay"] in ("flex", "inline-flex"), f"the chip's glyph row is a flex row, got {staged['chipDisplay']!r}")
check(staged["userRows"] == default["userRows"], f"staging sends nothing, got {staged['userRows']} user rows (was {default['userRows']})")

sent = browser_payload("report-sent.json")
check(sent["restateRows"] == 1, f"exactly one restate message is sent, got {sent['restateRows']}")
check(sent["sentText"].startswith("\u21ba Restating my last request"), sent["sentText"][:120])
check("> and does that hold for the pi log path too?" in sent["sentText"], "the message quotes the last request verbatim")
check("Answer it directly:" in sent["sentText"], "the message carries the instruction block")
check("Write it so it stands alone" in sent["sentText"], "the standing-alone rule is in the sent message")
check(sent["hasRuleAndDraft"] is True, f"the typed draft follows the rule: {sent['tail']!r}")
check(sent["ruleRendered"] is True, "the separating `---` renders as a horizontal rule")
check(sent["headingInRow"] is False, "the rule must not be parsed as a setext heading")
check(sent["chipHiddenAfterSend"] is True, "the chip is consumed by the send")
check(sent["draftAfterSend"] == "", "the composer is cleared after sending")
print(json.dumps({
    "commit": sys.argv[0],
    "session_id": None,
    "default": default,
    "shown": shown,
    "hidden": hidden,
    "expanded": expanded,
    "staged": {k: v for k, v in staged.items() if k != "chipTitle"},
    "phone": phone,
    "sent": {k: v for k, v in sent.items() if k != "sentText"},
    "sentEmpty": sent_empty,
    "ok": True,
}, indent=2))
PY

echo "PASS: commentary + restate verified in Docker; artifacts: $artifacts"
