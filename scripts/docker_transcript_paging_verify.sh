#!/usr/bin/env bash
# Docker-isolated real-browser verification for continuous transcript paging.
#
# The fixture (tests/fixtures/paging_broker.py) serves one Pi session whose log
# holds 700 alternating messages with tall, wrapping rows, and whose turn is
# permanently open, so the client renders its in-progress ("working") row at the
# end of the transcript. That row is the client's own statement of where the
# conversation ends, which makes "did the reader reach the end" observable
# without reading client internals.
#
# Scenario A (depth, upward): scroll #chat up in 40px rAF steps until no more
# content loads. The prepend path must keep the viewport anchored (no visual
# jump) and the pre-fix client trims the tail rows out of the DOM once its row
# window is exceeded, so afterwards the last rendered row is an old id.
#
# Scenario B (forward, downward): from that depth scroll back down in 40px steps.
# The last rendered row must become m700 and the working row must be the last row
# of the transcript. A client that can only page backwards stays stuck at the
# oldest rendered id; the failure line names that id.
#
# Also: /messages/newer is asserted (404/405 only on a pre-fix tree, reported as
# advisory there), and the jump control is exercised from a detached depth.
#
# Assertions are measured, never inferred from wall-clock sleeps: every wait is a
# bounded poll that prints its last observed state on failure.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
port="${CODOXEAR_PAGING_PORT:-19681}"
password="${CODOXEAR_PAGING_PASSWORD:-paging-password}"
image="codoxear-paging:working-tree"
container="codoxear-paging-${port}"
root="$(mktemp -d /tmp/codoxear-paging-build.XXXXXX)"
artifacts="$(mktemp -d /tmp/codoxear-paging-results.XXXXXX)"
home_dir="$root/home"
browser_session="codoxear-paging-$$"
readonly repo_root port password image container root artifacts home_dir browser_session
readonly -a docker=(sudo docker)

if [[ "$port" == "8743" ]]; then
  echo "refusing live Codoxear port 8743" >&2
  exit 2
fi
if [[ -n "${CODEXEAR_APP_DIR:-}${CODEX_WEB_APP_DIR:-}" ]]; then
  echo "refusing host app-dir override" >&2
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
  browser screenshot "$artifacts/fail.png" >/dev/null 2>&1 || true
  echo "artifacts=$artifacts" >&2
  exit 1
}

# Unwraps one agent-browser --json eval into the bare result value.
eval_result() {
  # $1 = js expression, $2 = destination json file
  browser eval "$1" --json > "$2.raw" 2>&1 || true
  python3 - "$2.raw" "$2" <<'PY'
import json, sys
try:
    raw = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    raise SystemExit(1)
if not isinstance(raw, dict) or raw.get("success") is not True:
    raise SystemExit(1)
with open(sys.argv[2], "w", encoding="utf-8") as handle:
    json.dump(raw.get("data", {}).get("result"), handle)
raise SystemExit(0)
PY
}

# Bounded poll: repeats one js probe until the assertion over its result holds.
probe_until() {
  # $1 = name, $2 = js expression, $3 = python expression over `p`
  local name="$1" js="$2" expr="$3" attempt
  for attempt in $(seq 1 "${4:-60}"); do
    if eval_result "$js" "$artifacts/probe-${name}.json" && python3 - "$artifacts/probe-${name}.json" "$expr" <<'PY'
import json, sys
try:
    p = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    raise SystemExit(1)
try:
    raise SystemExit(0 if eval(sys.argv[2], {"p": p}) else 1)
except Exception:
    raise SystemExit(1)
PY
    then
      return 0
    fi
    sleep 0.25
  done
  echo "last observed state for $name:" >&2
  cat "$artifacts/probe-${name}.json" >&2 2>/dev/null || true
  echo >&2
  return 1
}

# ---- Build context from the WORKING TREE (tracked files at their current
# working-tree state + untracked non-ignored files, minus local-only dirs),
# then rebuild the browser bundle INTO THE CONTEXT ONLY (same esbuild
# invocation as scripts/deploy.sh). The checkout stays untouched and the
# container always serves the working tree's ESM source, never the possibly
# stale tracked dist/app.bundle.js.
build_context="$root/build-context"
mkdir -p "$build_context/docker"
git -C "$repo_root" ls-files -z --cached --others --exclude-standard | python3 -c '
import sys
skip = (b".memory/", b"review/")
parts = sys.stdin.buffer.read().split(b"\0")
keep = [p for p in parts if p and not p.startswith(skip)]
sys.stdout.buffer.write(b"\0".join(keep) + b"\0")
' > "$root/context-files.nul"
tar --null --no-recursion -C "$repo_root" -T "$root/context-files.nul" -cf "$root/context.tar"
tar -C "$build_context" -xf "$root/context.tar"
npx --yes esbuild "$build_context/codoxear/static/app.js" --bundle --minify \
  --outfile="$build_context/codoxear/static/dist/app.bundle.js" --format=esm \
  > "$artifacts/esbuild.log" 2>&1 || fail "esbuild bundle rebuild failed; see $artifacts/esbuild.log"

mkdir -p "$home_dir/.local/share"
sudo chown -R 1000:1000 "$home_dir"
"${docker[@]}" build --file "$build_context/docker/sandbox.Dockerfile" --tag "$image" "$build_context" \
  > "$artifacts/docker-build.log" 2>&1 || fail "Docker image build failed"
"${docker[@]}" rm -f "$container" >/dev/null 2>&1 || true
"${docker[@]}" run --detach \
  --name "$container" \
  --publish "127.0.0.1:${port}:${port}" \
  --env HOME=/home/tester \
  --env CODEX_WEB_PASSWORD="$password" \
  --env CODEX_WEB_HOST=0.0.0.0 \
  --env CODEX_WEB_PORT="$port" \
  --env CODEX_WEB_DISCOVER_MIN_INTERVAL_SECONDS=0.1 \
  --env PYTHONPATH=/workspace \
  --env PYTHONDONTWRITEBYTECODE=1 \
  --mount "type=bind,src=$build_context,dst=/workspace,readonly" \
  --mount "type=bind,src=$home_dir,dst=/home/tester" \
  --workdir /workspace \
  "$image" \
  bash -c 'python3 tests/fixtures/paging_broker.py >"$HOME/fixture.log" 2>&1 & exec python3 -m codoxear.server' \
  > "$artifacts/container-id.txt" || fail "container start failed"

code=""
for _ in $(seq 1 160); do
  code="$(curl -sS -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/api/me" 2>/dev/null || true)"
  [[ "$code" == "401" ]] && break
  sleep 0.25
done
[[ "${code:-}" == "401" ]] || fail "server readiness failed"

cookie="$root/cookies.txt"
curl -fsS -c "$cookie" -H 'Content-Type: application/json' \
  --data "{\"password\":\"${password}\"}" "http://127.0.0.1:${port}/api/login" > "$artifacts/api-login.json"

# --- API: the session is listed, its log is bound, and its turn is open. ----
probe_session_state() {
  curl -fsS -b "$cookie" "http://127.0.0.1:${port}/api/sessions" > "$artifacts/api-sessions.json" 2>/dev/null || return 1
  python3 - "$artifacts/api-sessions.json" <<'PY'
import json, sys
body = json.load(open(sys.argv[1], encoding="utf-8"))
rows = body.get("sessions") if isinstance(body, dict) else body
row = next((r for r in rows or [] if r.get("session_id") == "paging"), None)
raise SystemExit(0 if row and row.get("busy") and row.get("log_path") else 1)
PY
}
for attempt in $(seq 1 80); do
  probe_session_state && break
  sleep 0.25
done
probe_session_state || fail "fixture session never listed with busy=true and a bound log"

curl -fsS -b "$cookie" "http://127.0.0.1:${port}/api/sessions/paging/messages/tail?limit=24" \
  > "$artifacts/api-tail.json"
python3 - "$artifacts/api-tail.json" <<'PY' || fail "tail page did not carry the last 24 messages of the fixture log"
import json, sys
body = json.load(open(sys.argv[1], encoding="utf-8"))
events = body.get("events") or []
texts = [str(e.get("text") or "") for e in events]
assert len(events) == 24, len(events)
assert texts and texts[-1].startswith("m700 "), texts[-1][:40]
assert events[-1].get("role") == "user", events[-1].get("role")
assert all(e.get("history_cursor") for e in events), "tail rows must carry history cursors"
assert body.get("busy") is True, body.get("busy")
assert body.get("has_older") and body.get("history_cursor"), body.get("has_older")
PY

# --- Browser: log in, select the session, wait for the rendered tail. -------
browser set viewport 1280 800 >/dev/null 2>&1 || fail "viewport failed"
browser open "http://127.0.0.1:${port}/" > "$artifacts/browser-open.txt" 2>&1 || fail "browser open failed"
browser errors --clear --json >/dev/null 2>&1 || true
browser console --clear --json >/dev/null 2>&1 || true
browser fill '#pw' "$password" >/dev/null 2>&1 || fail "login fill failed"
browser click '#loginBtn' >/dev/null 2>&1 || fail "login click failed"
probe_until login 'document.querySelectorAll("#sessions .session").length' 'isinstance(p, int) and p > 0' 80 \
  || fail "session list never rendered"

# Every request the page makes from here on is recorded when it answers >= 400,
# because a console "Failed to load resource" entry carries no URL and the
# actionable fact is which endpoint the client asked for and was refused.
cat > "$root/eval-http-recorder.js" <<'JS'
(() => {
  window.__pagingHttpErrors = [];
  const record = (url, status) => {
    if (status >= 400) window.__pagingHttpErrors.push({ url: String(url).slice(0, 300), status: status });
  };
  if (typeof window.fetch === "function" && !window.fetch.__pagingRecorder) {
    const original = window.fetch;
    const wrapped = function () {
      const url = typeof arguments[0] === "string" ? arguments[0] : (arguments[0] && arguments[0].url) || "";
      return original.apply(this, arguments).then((response) => { record(url, response.status); return response; });
    };
    wrapped.__pagingRecorder = true;
    window.fetch = wrapped;
  }
  const open = XMLHttpRequest.prototype.open;
  const send = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.open = function (method, url) {
    this.__pagingUrl = url;
    return open.apply(this, arguments);
  };
  XMLHttpRequest.prototype.send = function () {
    if (this.__pagingUrl) this.addEventListener("loadend", () => record(this.__pagingUrl, this.status));
    return send.apply(this, arguments);
  };
  return "installed";
})()
JS
eval_result "$(cat "$root/eval-http-recorder.js")" "$artifacts/http-recorder.json" \
  || fail "could not install the HTTP error recorder"
rm -f "$root/eval-http-recorder.js"
browser click '#sessions .session' >/dev/null 2>&1 || fail "session selection failed"
probe_until tail-rendered '(() => {
  const inner = document.querySelector("#chatInner");
  const chat = document.querySelector("#chat");
  if (!inner || !chat) return null;
  const rows = inner.querySelectorAll(".msg-row[data-message-id]");
  const last = rows.length ? rows[rows.length - 1] : null;
  const md = last ? last.querySelector(".md") : null;
  return {
    rows: rows.length,
    lastId: last ? last.dataset.messageId : null,
    lastIndex: md ? (String(md.textContent).trim().match(/^m(\d+)\b/) || [])[1] || null : null,
    typing: Boolean(document.querySelector(".msg.typing")),
    atBottom: chat.scrollTop + chat.clientHeight >= chat.scrollHeight - 2,
    scrollTop: Math.round(chat.scrollTop),
    scrollHeight: chat.scrollHeight,
    clientHeight: chat.clientHeight,
  };
})()' 'isinstance(p, dict) and p["lastIndex"] == "700" and p["typing"] and p["atBottom"] and p["rows"] > 8' 120 \
  || fail "client never settled on the live tail"
browser screenshot "$artifacts/01-tail.png" >/dev/null 2>&1 || true

# --- Instrumentation: one eval installs a rAF sampler + scripted scroll.
#     The long work runs detached and publishes progress/results on globals,
#     because a single eval call cannot be trusted to stay alive for a minute.
cat > "$root/eval-phases.js" <<'JS'
(() => {
  const chat = document.querySelector("#chat");
  const inner = document.querySelector("#chatInner");
  if (!chat || !inner) return { started: false, error: "missing #chat or #chatInner" };
  const ROWS = ".msg-row[data-message-id]";
  const TAIL_INDEX = 700;
  const STEP = 40;
  // A reader scrolls in bursts and pauses. The pause is not cosmetic: the client
  // cancels an in-flight older-page request while the reader keeps scrolling, so
  // a scroll stream that never stops is also a page that never lands.
  const BURST_FRAMES = 16;
  const PAUSE_FRAMES = 18;          // ~300 ms between bursts
  const STALLED_PAUSES = 7;         // ~2 s of pauses with no page landing
  const LOG_COLUMNS = ["frame", "scrollTop", "scrollHeight", "anchorTop", "ownStep",
    "residual", "lastIndex", "firstIndex", "typing", "lastRowDataMessageId", "anchorDataMessageId"];
  window.__pagingResult = null;
  window.__pagingProgress = { phase: "boot", frames: 0 };
  const frame = () => new Promise((resolve) => requestAnimationFrame(() => resolve()));
  const allRows = () => inner.querySelectorAll(ROWS);
  // The server derives each row's data-message-id (content hashes for assistant
  // rows, byte-offset ids for user rows), so the fixture's message number is read
  // from the row's own text, which begins with "m<N> ". Both are recorded: the DOM
  // id is what the client keys rows on, the number is what the fixture asserts.
  const indexCache = new Map();
  const indexOf = (node) => {
    if (!node) return null;
    const id = node.dataset.messageId || "";
    if (id && indexCache.has(id)) return indexCache.get(id);
    const md = node.querySelector(".md");
    const match = /^m(\d+)\b/.exec(((md && md.textContent) || "").trim());
    const value = match ? Number(match[1]) : null;
    if (id) indexCache.set(id, value);
    return value;
  };
  const lastRowNode = () => {
    const rows = allRows();
    return rows.length ? rows[rows.length - 1] : null;
  };
  const firstRowNode = () => {
    const rows = allRows();
    return rows.length ? rows[0] : null;
  };
  const lastRowId = () => {
    const node = lastRowNode();
    return node ? node.dataset.messageId : null;
  };
  const typingNode = () => document.querySelector(".msg.typing");
  const typingIsLastRow = () => {
    const bubble = typingNode();
    if (!bubble) return false;
    const row = bubble.closest(".msg-row");
    const rows = inner.querySelectorAll(".msg-row");
    return Boolean(row) && rows.length > 0 && rows[rows.length - 1] === row;
  };
  const rowNode = (id) => (id ? inner.querySelector('.msg-row[data-message-id="' + id + '"]') : null);
  const firstVisibleId = () => {
    const box = chat.getBoundingClientRect();
    for (const row of allRows()) {
      if (row.getBoundingClientRect().bottom > box.top + 1) return row.dataset.messageId;
    }
    return lastRowId();
  };
  const tailRowId = lastRowId();
  const snapshot = () => ({
    scrollTop: Math.round(chat.scrollTop),
    scrollHeight: chat.scrollHeight,
    clientHeight: chat.clientHeight,
    atBottom: chat.scrollTop + chat.clientHeight >= chat.scrollHeight - 2,
    lastId: lastRowId(),
    lastIndex: indexOf(lastRowNode()),
    firstId: firstRowNode() ? firstRowNode().dataset.messageId : null,
    firstIndex: indexOf(firstRowNode()),
    typing: Boolean(typingNode()),
    typingIsLastRow: typingIsLastRow(),
    tailRendered: Boolean(rowNode(tailRowId)),
    rows: allRows().length,
  });

  // One phase = a burst/pause scroll in one direction, sampled every animation
  // frame.
  //
  // The no-jump metric: the anchor row's screen-space top may only change by the
  // scroll this phase itself performed in that frame. `ownStep` is measured
  // against the frame-start scrollTop, so a *correct* prepend or append (which
  // moves scrollTop by the inserted height and leaves the reader's view
  // untouched) contributes nothing, while content that shifts the reader's view
  // without a matching scroll shows up as residual, in the hundreds or thousands
  // of pixels.
  async function phase(options) {
    const sign = options.direction === "down" ? 1 : -1;
    const start = snapshot();
    let anchor = options.anchorId || firstVisibleId();
    let prev = null;
    let travelled = 0, frames = 0;
    let residualMax = 0, residualWorst = null, residualSamples = 0, growthPx = 0;
    let lastHeight = start.scrollHeight;
    let prevLastIndex = start.lastIndex, prevTyping = start.typing, prevFirstIndex = start.firstIndex;
    let anchorRepicks = 0, stopReason = "frame-cap";
    let stepping = true, stepFrames = 0, pauseFrames = 0, growthInPause = 0, stalledPauses = 0;
    let burstStep = 0, lastBurstStep = 0;
    let depthState = null, reachedAt = 0;
    const events = [], log = [];
    while (frames < options.maxFrames) {
      await frame();
      frames += 1;
      if (!rowNode(anchor)) {
        anchor = firstVisibleId() || lastRowId();
        anchorRepicks += 1;
        events.push({ f: frames, kind: "anchor-repick", id: anchor });
        prev = null;
      }
      const before = chat.scrollTop;
      let ownStep = 0;
      if (stepping) {
        const applied = Math.max(0, before + sign * STEP) - before;
        if (applied !== 0) {
          chat.scrollTop = before + applied;
          // A synthetic scrollTop write fires a scroll event but not the wheel
          // path, so the reader gesture is announced the way the app expects.
          chat.dispatchEvent(new WheelEvent("wheel", { deltaY: -applied, bubbles: true, cancelable: true }));
        }
        ownStep = chat.scrollTop - before;
        travelled += Math.abs(ownStep);
        burstStep += Math.abs(ownStep);
        stepFrames += 1;
        if (stepFrames >= BURST_FRAMES) {
          stepping = false; stepFrames = 0; pauseFrames = 0; growthInPause = 0;
          lastBurstStep = burstStep; burstStep = 0;
        }
      } else {
        pauseFrames += 1;
      }
      const node = rowNode(anchor);
      const top = node ? node.getBoundingClientRect().top : null;
      const height = chat.scrollHeight;
      const grew = height - lastHeight;
      if (grew !== 0) {
        growthPx += Math.abs(grew);
        events.push({ f: frames, kind: "content", by: grew });
        lastHeight = height;
        if (!stepping) growthInPause += Math.abs(grew);
      }
      const lastIndex = indexOf(lastRowNode());
      const lastId = lastRowId();
      const typing = Boolean(typingNode());
      const firstIndex = indexOf(firstRowNode());
      const tailRendered = Boolean(rowNode(tailRowId));
      if (lastIndex !== prevLastIndex) {
        events.push({ f: frames, kind: "last", from: prevLastIndex, to: lastIndex, id: lastId });
        prevLastIndex = lastIndex;
      }
      if (typing !== prevTyping) {
        events.push({ f: frames, kind: "typing", present: typing });
        prevTyping = typing;
      }
      if (firstIndex !== prevFirstIndex) {
        events.push({ f: frames, kind: "first", from: prevFirstIndex, to: firstIndex });
        prevFirstIndex = firstIndex;
      }
      const counting = !(options.stopIndex && lastIndex === options.stopIndex);
      let residual = null;
      if (top !== null && prev !== null && prev.anchor === anchor && counting) {
        residual = Math.abs((top - prev.top) + ownStep);
        residualSamples += 1;
        if (residual > residualMax) {
          residualMax = residual;
          residualWorst = { f: frames, residual, top, prevTop: prev.top, ownStep, lastIndex, lastId, stepping };
        }
      }
      prev = top === null ? null : { anchor, top };
      // Every frame is recorded, one row per animation frame, in the column
      // order named by LOG_COLUMNS below.
      log.push([
        frames, Math.round(chat.scrollTop), height,
        top === null ? null : Math.round(top),
        ownStep, residual === null ? null : Math.round(residual * 100) / 100,
        lastIndex, firstIndex, typing ? 1 : 0, lastId, anchor,
      ]);
      if (!tailRendered && !depthState) {
        depthState = {
          frame: frames, lastIndex, lastId, firstIndex,
          rows: allRows().length, typing, typingIsLastRow: typingIsLastRow(),
          travelledPx: Math.round(travelled),
        };
        events.push({ f: frames, kind: "depth", lastIndex, typing });
      }
      if (frames % 10 === 0) {
        window.__pagingProgress = {
          phase: options.name, frames, travelledPx: Math.round(travelled),
          lastIndex, lastId, typing, rows: allRows().length,
          scrollTop: Math.round(chat.scrollTop), scrollHeight: height, stepping,
        };
      }
      if (travelled >= options.budgetPx) { stopReason = "travel-budget"; break; }
      // Reaching the last message is not the same as being settled at the tail:
      // the forward page lands below the viewport, and the working row only comes
      // back once the window really ends at the log's end. Keep scrolling for a
      // bounded settle window (excluded from the no-jump metric, which stops
      // counting at the last message) before taking the final snapshot.
      if (options.stopIndex && lastIndex === options.stopIndex) {
        if (!reachedAt) reachedAt = frames;
        if (frames - reachedAt >= (options.settleFrames || 0)) { stopReason = "reached-last-message"; break; }
      }
      // Depth is measured as distance from the real last message, not as a row
      // count: a client that trims keeps its row count capped, so the row count
      // never grows past the window while the window itself walks further away
      // from the tail.
      if (options.stopDepthMargin && !tailRendered && typeof lastIndex === "number"
          && lastIndex <= TAIL_INDEX - options.stopDepthMargin) {
        stopReason = "depth-reached";
        break;
      }
      if (!stepping && pauseFrames >= PAUSE_FRAMES) {
        // A pause only proves the log is exhausted while the viewport cannot
        // advance either: a burst that moved the reader is progress even when no
        // page landed in its pause.
        if (growthInPause > 0 || lastBurstStep > 0) stalledPauses = 0; else stalledPauses += 1;
        stepping = true; stepFrames = 0; pauseFrames = 0; growthInPause = 0;
        if (stalledPauses >= STALLED_PAUSES) { stopReason = "no-progress"; break; }
      }
    }
    const end = snapshot();
    window.__pagingProgress = { phase: options.name + ":done", frames, travelledPx: Math.round(travelled) };
    return {
      name: options.name, direction: options.direction, stopReason, frames,
      travelledPx: Math.round(travelled), growthPx: Math.round(growthPx),
      residualMaxPx: Math.round(residualMax * 100) / 100, residualWorst, residualSamples,
      anchorRepicks, start, end, depthState,
      tailRendered: Boolean(rowNode(tailRowId)),
      tailRowId, logColumns: LOG_COLUMNS, log, events,
    };
  }

  (async () => {
    try {
      const a = await phase({
        name: "A", direction: "up", budgetPx: 120000, maxFrames: 2400,
        stopIndex: null, stopDepthMargin: 120,
      });
      window.__pagingLogA = a.log; delete a.log;
      const b = await phase({
        name: "B", direction: "down", budgetPx: 160000, maxFrames: 3000,
        stopIndex: TAIL_INDEX, stopDepthMargin: null, settleFrames: 70,
      });
      window.__pagingLogB = b.log; delete b.log;
      window.__pagingResult = { ok: true, A: a, B: b };
    } catch (error) {
      window.__pagingResult = { ok: false, error: String((error && error.stack) || error) };
    }
  })();
  window.__pagingProgress = { phase: "A", frames: 0 };
  return { started: true, rows: allRows().length, lastId: tailRowId, lastIndex: indexOf(lastRowNode()), typing: Boolean(typingNode()) };
})()
JS

eval_result "$(cat "$root/eval-phases.js")" "$artifacts/paging-start.json" \
  || fail "could not install the paging sampler"
python3 - "$artifacts/paging-start.json" <<'PY' || fail "sampler did not start"
import json, sys
body = json.load(open(sys.argv[1], encoding="utf-8"))
assert body.get("started") is True, body
assert body.get("lastIndex") == 700 and body.get("typing") is True, body
PY
rm -f "$root/eval-phases.js"

paging_ready=""
for attempt in $(seq 1 400); do
  eval_result 'window.__pagingResult' "$artifacts/paging-result.json" \
    && python3 - "$artifacts/paging-result.json" <<'PY' && { paging_ready=1; break; }
import json, sys
body = json.load(open(sys.argv[1], encoding="utf-8"))
raise SystemExit(0 if isinstance(body, dict) else 1)
PY
  eval_result 'window.__pagingProgress' "$artifacts/paging-progress.json" || true
  sleep 0.5
done
if [[ -z "$paging_ready" ]]; then
  echo "last observed progress:" >&2
  cat "$artifacts/paging-progress.json" >&2 2>/dev/null || true
  echo >&2
  fail "scroll scenarios never completed"
fi
eval_result 'window.__pagingLogA' "$artifacts/frames-A.json" || true
eval_result 'window.__pagingLogB' "$artifacts/frames-B.json" || true
browser screenshot "$artifacts/02-after-phases.png" >/dev/null 2>&1 || true

# --- Forward-page endpoint probe (mandatory once the route exists). ---------
python3 - "$artifacts/api-tail.json" "$root/newer-url.txt" <<'PY'
import json, sys, urllib.parse
body = json.load(open(sys.argv[1], encoding="utf-8"))
events = body.get("events") or []
cursor = None
for event in events:
    if isinstance(event.get("history_cursor"), str) and event["history_cursor"]:
        cursor = event["history_cursor"]
        if (event.get("message_id") or "") not in ("m677", "m678"):
            break
if cursor is None:
    raise SystemExit("no history cursor in the tail page")
open(sys.argv[2], "w", encoding="utf-8").write(urllib.parse.quote(cursor, safe=""))
PY
newer_cursor="$(cat "$root/newer-url.txt")"
newer_code="$(curl -sS -o "$artifacts/api-newer-body.json" -w '%{http_code}' -b "$cookie" \
  "http://127.0.0.1:${port}/api/sessions/paging/messages/newer?cursor=${newer_cursor}&limit=20" 2>/dev/null || echo "000")"
printf '{"status": %s}\n' "$newer_code" > "$artifacts/api-newer.json"
python3 - "$artifacts/api-newer.json" "$artifacts/api-newer-body.json" <<'PY'
import json, sys
status = json.load(open(sys.argv[1], encoding="utf-8"))["status"]
try:
    body = json.load(open(sys.argv[2], encoding="utf-8"))
except Exception:
    body = None
json.dump({"status": status, "body": body}, open(sys.argv[1], "w", encoding="utf-8"))
PY

# --- Jump-to-latest from a deep position. ----------------------------------
cat > "$root/eval-jump-prep.js" <<'JS'
(() => {
  // Scroll up until the log's end has genuinely left the DOM, so the click below
  // is a jump from depth rather than a no-op at the tail the down-phase already
  // reached. Bounded, and the eval reports whether depth was reached.
  const chat = document.querySelector("#chat");
  const inner = document.querySelector("#chatInner");
  if (!chat || !inner) return { started: false };
  window.__jumpPrep = false;
  const frame = () => new Promise((resolve) => requestAnimationFrame(() => resolve()));
  const lastIndex = () => {
    const rows = inner.querySelectorAll(".msg-row[data-message-id]");
    if (!rows.length) return null;
    const md = rows[rows.length - 1].querySelector(".md");
    const match = /^m(\d+)\b/.exec(((md && md.textContent) || "").trim());
    return match ? Number(match[1]) : null;
  };
  (async () => {
    for (let i = 0; i < 1400; i += 1) {
      const index = lastIndex();
      if (index !== null && index < 700) break;
      const before = chat.scrollTop;
      const applied = Math.max(0, before - 40) - before;
      if (applied !== 0) {
        chat.scrollTop = before + applied;
        chat.dispatchEvent(new WheelEvent("wheel", { deltaY: -applied, bubbles: true, cancelable: true }));
      }
      await frame();
      // Let an in-flight page land before asking whether the tail is still there.
      if (i % 40 === 39) { for (let k = 0; k < 6; k += 1) await frame(); }
    }
    window.__jumpPrep = true;
  })();
  return { started: true };
})()
JS
eval_result "$(cat "$root/eval-jump-prep.js")" "$artifacts/jump-prep.json" || fail "jump prep failed"
rm -f "$root/eval-jump-prep.js"
for attempt in $(seq 1 80); do
  if eval_result 'window.__jumpPrep' "$artifacts/jump-ready.json" \
    && grep -q 'true' "$artifacts/jump-ready.json"; then
    break
  fi
  sleep 0.25
done

JUMP_PROBE='(() => {
  const chat = document.querySelector("#chat");
  const inner = document.querySelector("#chatInner");
  const rows = inner ? inner.querySelectorAll(".msg-row[data-message-id]") : [];
  const bubble = document.querySelector(".msg.typing");
  const typingRow = bubble ? bubble.closest(".msg-row") : null;
  const allMsgRows = inner ? inner.querySelectorAll(".msg-row") : [];
  const btn = document.querySelector("#jumpBtn");
  const indexOf = (node) => {
    const md = node ? node.querySelector(".md") : null;
    const match = /^m(\d+)\b/.exec(((md && md.textContent) || "").trim());
    return match ? Number(match[1]) : null;
  };
  return {
    lastId: rows.length ? rows[rows.length - 1].dataset.messageId : null,
    lastIndex: rows.length ? indexOf(rows[rows.length - 1]) : null,
    firstIndex: rows.length ? indexOf(rows[0]) : null,
    rows: rows.length,
    typing: Boolean(bubble),
    typingIsLastRow: Boolean(typingRow) && allMsgRows.length > 0 && allMsgRows[allMsgRows.length - 1] === typingRow,
    atBottom: chat ? chat.scrollTop + chat.clientHeight >= chat.scrollHeight - 2 : null,
    jumpVisible: Boolean(btn) && btn.style.display !== "none" && btn.getBoundingClientRect().width > 0,
    jumpDisplay: btn ? btn.style.display : null,
  };
})()'
eval_result "$JUMP_PROBE" "$artifacts/jump-before.json" || fail "jump pre-click probe failed"
jump_clicked=""
if python3 - "$artifacts/jump-before.json" <<'PY'
import json, sys
state = json.load(open(sys.argv[1], encoding="utf-8"))
raise SystemExit(0 if isinstance(state, dict) and state.get("jumpVisible") else 1)
PY
then
  browser click '#jumpBtn' >/dev/null 2>&1 && jump_clicked=1 || true
fi
if [[ -n "$jump_clicked" ]]; then
  for attempt in $(seq 1 60); do
    eval_result "$JUMP_PROBE" "$artifacts/jump-after.json" || true
    if python3 - "$artifacts/jump-after.json" <<'PY'
import json, sys
state = json.load(open(sys.argv[1], encoding="utf-8"))
ok = isinstance(state, dict) and state.get("lastIndex") == 700 and state.get("typing") is True and state.get("typingIsLastRow") is True
raise SystemExit(0 if ok else 1)
PY
    then
      break
    fi
    sleep 0.25
  done
fi
browser screenshot "$artifacts/03-jump.png" >/dev/null 2>&1 || true

# --- Page errors / console errors. -----------------------------------------
eval_result 'window.__pagingHttpErrors' "$artifacts/http-errors.json" || true
browser errors --json > "$artifacts/browser-errors.json" 2>&1 || true
browser console --json > "$artifacts/browser-console.json" 2>&1 || true
"${docker[@]}" logs "$container" > "$artifacts/server.log" 2>&1 || true

# --- Verdict. --------------------------------------------------------------
set +e
python3 - "$artifacts" <<'PY'
import json, os, sys

artifacts = sys.argv[1]


def load(name, default=None):
    path = os.path.join(artifacts, name)
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return default


def text_value(entry):
    if isinstance(entry, dict):
        for key in ("text", "message", "msg", "description"):
            value = entry.get(key)
            if isinstance(value, str):
                return value
        return json.dumps(entry)[:400]
    return str(entry)


def entry_is_error(entry):
    if isinstance(entry, dict):
        for key in ("type", "level", "kind"):
            value = entry.get(key)
            if isinstance(value, str) and value.lower() in ("error", "fatal", "uncaught"):
                return True
    return False


checks = []


def check(check_id, ok, detail, advisory=False):
    checks.append({"id": check_id, "ok": bool(ok), "detail": detail, "advisory": bool(advisory)})
    return ok


result = load("paging-result.json") or {}
measured = {}
if not isinstance(result, dict) or result.get("ok") is not True:
    check("phases.completed", False, "scroll scenarios produced no result: %s" % json.dumps(result)[:400])
    a, b = {}, {}
else:
    check("phases.completed", True, "both scroll phases ran")
    a, b = result.get("A") or {}, result.get("B") or {}

# ---- Scenario A: depth while scrolling up.
start = a.get("start") or {}
end = a.get("end") or {}
measured["A"] = {
    "stopReason": a.get("stopReason"),
    "frames": a.get("frames"),
    "travelledPx": a.get("travelledPx"),
    "growthPx": a.get("growthPx"),
    "residualMaxPx": a.get("residualMaxPx"),
    "residualSamples": a.get("residualSamples"),
    "residualWorst": a.get("residualWorst"),
    "anchorRepicks": a.get("anchorRepicks"),
    "start": start,
    "end": end,
    "tailRendered": a.get("tailRendered"),
    "depthState": a.get("depthState"),
    "events": (a.get("events") or [])[:24],
}
check(
    "A.start-at-live-tail",
    bool(start) and start.get("atBottom") is True and start.get("lastIndex") == 700,
    "scrollTop+clientHeight >= scrollHeight-2 at start: %s (scrollTop=%s clientHeight=%s scrollHeight=%s), last row=m%s (data-message-id=%s)"
    % (
        start.get("atBottom"),
        start.get("scrollTop"),
        start.get("clientHeight"),
        start.get("scrollHeight"),
        start.get("lastIndex"),
        start.get("lastId"),
    ),
)
check(
    "A.tail-out-of-dom",
    bool(end) and end.get("lastIndex") != 700 and a.get("tailRendered") is False,
    "after scrolling up %spx in %s frames (%s): last rendered row=m%s (data-message-id=%s), m700 still rendered=%s, rendered rows=%s"
    % (a.get("travelledPx"), a.get("frames"), a.get("stopReason"), end.get("lastIndex"), end.get("lastId"),
       a.get("tailRendered"), end.get("rows")),
)
residual_max = a.get("residualMaxPx")
check(
    "A.no-visual-jump",
    isinstance(residual_max, (int, float)) and residual_max <= 3,
    "max unexplained anchor shift while prepending = %s px over %s samples (limit 3); worst=%s"
    % (residual_max, a.get("residualSamples"), json.dumps(a.get("residualWorst"))),
)
old_index = end.get("lastIndex")
check(
    "A.no-working-row-at-depth",
    end.get("typing") is False and isinstance(old_index, int) and old_index < 700,
    "at depth: .msg.typing rendered=%s, last rendered row=m%s, %s rows short of the real last message "
    "(a detached window that still shows the working row claims an end that is not the conversation's end)"
    % (end.get("typing"), old_index, (700 - old_index) if isinstance(old_index, int) else "?"),
)

# ---- Scenario B: the bug — scroll back down to the real last message.
b_end = b.get("end") or {}
measured["B"] = {
    "stopReason": b.get("stopReason"),
    "frames": b.get("frames"),
    "travelledPx": b.get("travelledPx"),
    "growthPx": b.get("growthPx"),
    "residualMaxPx": b.get("residualMaxPx"),
    "residualSamples": b.get("residualSamples"),
    "residualWorst": b.get("residualWorst"),
    "anchorRepicks": b.get("anchorRepicks"),
    "start": b.get("start"),
    "end": b_end,
    "events": (b.get("events") or [])[:24],
}
check(
    "B.reaches-last-message",
    b_end.get("lastIndex") == 700,
    "after scrolling down %spx in %s frames (%s): last rendered row=m%s (data-message-id=%s), expected m700; "
    "first rendered row=m%s; rendered rows=%s"
    % (b.get("travelledPx"), b.get("frames"), b.get("stopReason"), b_end.get("lastIndex"),
       b_end.get("lastId"), b_end.get("firstIndex"), b_end.get("rows")),
)
check(
    "B.working-row-last",
    b_end.get("typing") is True and b_end.get("typingIsLastRow") is True,
    "at the bottom: .msg.typing rendered=%s and is the last transcript row=%s"
    % (b_end.get("typing"), b_end.get("typingIsLastRow")),
)
residual_max_b = b.get("residualMaxPx")
check(
    "B.no-visual-jump",
    isinstance(residual_max_b, (int, float)) and residual_max_b <= 3,
    "max unexplained anchor shift while scrolling down = %s px over %s samples (limit 3); worst=%s"
    % (residual_max_b, b.get("residualSamples"), json.dumps(b.get("residualWorst"))),
)

# ---- Forward-page endpoint.
newer = load("api-newer.json") or {}
status = newer.get("status")
body = newer.get("body")
measured["messagesNewer"] = {"status": status, "response": (json.dumps(body)[:600] if body is not None else None)}
if status in (404, 405):
    check(
        "api.messages-newer",
        True,
        "endpoint absent (pre-fix): GET /api/sessions/paging/messages/newer -> %s. NOTE: this assertion becomes "
        "mandatory as soon as the route exists; the harness enforces it automatically on any status other than 404/405." % status,
        advisory=True,
    )
else:
    events = body.get("events") if isinstance(body, dict) else None
    ok = status == 200 and isinstance(events, list) and len(events) > 0 and isinstance(body.get("has_newer"), bool)
    check(
        "api.messages-newer",
        ok,
        "GET /api/sessions/paging/messages/newer -> %s, events=%s, has_newer=%s"
        % (status, len(events) if isinstance(events, list) else None,
           body.get("has_newer") if isinstance(body, dict) else None),
    )

# ---- Jump to latest from depth.
before = load("jump-before.json") or {}
after = load("jump-after.json") or {}
measured["jump"] = {"before": before, "after": after, "clicked": os.path.exists(os.path.join(artifacts, "jump-after.json"))}
check(
    "jump.starts-detached",
    isinstance(before, dict) and isinstance(before.get("lastIndex"), int) and before.get("lastIndex") < 700,
    "pre-click window: last rendered row=m%s (rows=%s), working row=%s — the jump must start with the log's end out of the DOM"
    % (before.get("lastIndex"), before.get("rows"), before.get("typing")),
)
check(
    "jump.lands-on-live-tail",
    bool(isinstance(after, dict) and after.get("lastIndex") == 700 and after.get("typing") is True
         and after.get("typingIsLastRow") is True),
    "from depth (last row before=m%s id=%s, jump button visible=%s) clicking #jumpBtn landed at last row=m%s id=%s with working row=%s (is last row=%s)"
    % (before.get("lastIndex"), before.get("lastId"), before.get("jumpVisible"), after.get("lastIndex"), after.get("lastId"),
       after.get("typing"), after.get("typingIsLastRow")),
)

# ---- Browser errors.
errors = load("browser-errors.json")
if isinstance(errors, dict):
    errors = errors.get("data", {}).get("errors", errors.get("errors"))
errors = errors or []
measured["pageErrors"] = [text_value(entry) for entry in errors][:10]
check("browser.no-page-errors", not errors, "page errors: %s" % (json.dumps(measured["pageErrors"]) if errors else "none"))

http_errors = load("http-errors.json")
if not isinstance(http_errors, list):
    http_errors = []
measured["httpErrors"] = http_errors[:10]

console = load("browser-console.json")
if isinstance(console, dict):
    console = console.get("data", {}).get("messages", console.get("messages", console.get("console")))
console = console or []
fatal = [text_value(entry) for entry in console if entry_is_error(entry)]
measured["consoleErrors"] = fatal[:10]
check(
    "browser.no-console-errors",
    not fatal,
    "fatal console entries: %s; requests the page was refused with >=400: %s"
    % (json.dumps(fatal) if fatal else "none", json.dumps(http_errors[:10]) if http_errors else "none"),
)

failed = [entry for entry in checks if not entry["ok"]]
summary = {
    "ok": not failed,
    "checks": checks,
    "measured": measured,
    "artifacts": artifacts,
    "logs": {
        "framesA": os.path.join(artifacts, "frames-A.json"),
        "framesB": os.path.join(artifacts, "frames-B.json"),
    },
}
with open(os.path.join(artifacts, "summary.json"), "w", encoding="utf-8") as handle:
    json.dump(summary, handle, indent=2)

for entry in checks:
    marker = "PASS" if entry["ok"] else ("ADVISORY" if entry["advisory"] else "FAIL")
    print("%-8s %-28s %s" % (marker, entry["id"], entry["detail"]))
print()
print(json.dumps({"ok": summary["ok"], "checks": [
    {"id": e["id"], "ok": e["ok"], "advisory": e["advisory"]} for e in checks],
    "measured": {
        "A": {k: measured.get("A", {}).get(k) for k in
              ("stopReason", "frames", "travelledPx", "residualMaxPx", "residualSamples", "anchorRepicks")},
        "A.end": measured.get("A", {}).get("end"),
        "B": {k: measured.get("B", {}).get(k) for k in
              ("stopReason", "frames", "travelledPx", "growthPx", "residualMaxPx", "residualSamples", "anchorRepicks")},
        "B.end": measured.get("B", {}).get("end"),
        "messagesNewer": {"status": measured.get("messagesNewer", {}).get("status")},
        "jump": measured.get("jump"),
        "pageErrors": measured.get("pageErrors"),
        "consoleErrors": measured.get("consoleErrors"),
        "httpErrors": measured.get("httpErrors"),
    },
    "artifacts": artifacts}, indent=2))
sys.exit(0 if summary["ok"] else 1)
PY
status=$?
set -e

echo "artifacts=$artifacts"
if [[ "$status" -ne 0 ]]; then
  echo "FAIL: transcript paging verification (see the failing checks above; summary: $artifacts/summary.json)" >&2
  exit 1
fi
echo "PASS: transcript paging verified end to end"
