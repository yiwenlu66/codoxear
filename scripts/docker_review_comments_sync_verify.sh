#!/usr/bin/env bash
# Docker-isolated behavioral verifier for cross-device review-comment sync
# (server authority + item-level last-writer-wins + tombstones).
#
# Like docker_draft_verify.sh, this builds its image from the CURRENT WORKING
# TREE (the feature is uncommitted). The browser bundle is rebuilt with the
# deploy.sh esbuild invocation inside the throwaway build context only; the
# checkout's tracked codoxear/static/dist/app.bundle.js is never modified.
#
# Fixture: a stdlib OpenAI-compatible streaming provider runs INSIDE the
# container on 127.0.0.1:19694 (no host credentials are copied), Pi's
# bootstrap `pi -p` turn goes through it, so the broker session has a real
# assistant reply whose prose the UI can select and comment on.
#
# Verified behavior (contract: .memory/tasks/2026-12-03-review-comments-
# cross-device-sync/PROMPT.md):
#   API (two cookie jars): auth/404/400/413 gates; {ok,rev,items} shape;
#     rev is a millisecond hybrid logical clock that strictly increases on
#     every write; GET returns the same complete set as the last write;
#     client B's upsert of a different id keeps client A's item (the check a
#     whole-list-replace implementation fails); delete leaves a tombstone, a
#     later upsert resurrects with a higher rev; delete of an unknown id
#     writes a tombstone; rejected writes change nothing; the session row's
#     review_comments_rev tracks the last write (0.0 when untouched).
#   UI (two agent-browser sessions = two independent browser profiles):
#     A saves a comment on real assistant prose; fresh B shows it without a
#     reload; a wire-level edit (another device's upsert) re-renders in both
#     open contexts; B deletes it and A's pill disappears without a reload;
#     nobody resurrects it (settle window, reload + re-select in both); no
#     page errors.
#   Persistence: a server-only in-container restart (exact recorded PID)
#     keeps the set and rev byte-for-byte, and review_comments.json holds it.
#   Deletion (LAST, it tears down the broker): POST /api/sessions/<sid>/delete
#     removes the server entry, and open clients do not recreate it.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
port="${CODOXEAR_REVIEW_SYNC_VERIFY_PORT:-19681}"
password="docker-review-sync-verify-password"
short_id="$(git -C "$repo_root" rev-parse --short=12 HEAD)"
image="codoxear-review-sync-verify:${short_id}-${port}"
container="codoxear-review-sync-verify-${short_id}-${port}"
provider_port=19694
root="$(mktemp -d /tmp/codoxear-review-sync-verify.XXXXXX)"
artifacts="$(mktemp -d /tmp/codoxear-review-sync-verify-results.XXXXXX)"
home_dir="$root/home"
browser_a="codoxear-review-sync-a-$$"
browser_b="codoxear-review-sync-b-$$"
readonly repo_root port password short_id image container provider_port root artifacts home_dir browser_a browser_b
readonly -a docker=(sudo docker)

if [[ "$port" == "8743" ]]; then
  echo "refusing live Codoxear port 8743" >&2
  exit 2
fi
if [[ -n "${CODEXEAR_APP_DIR:-}${CODEX_WEB_APP_DIR:-}" ]]; then
  echo "refusing host app-dir override; unset CODEXEAR_APP_DIR and CODEX_WEB_APP_DIR" >&2
  exit 2
fi
for tool in agent-browser curl npx python3; do
  command -v "$tool" >/dev/null || { echo "$tool is required" >&2; exit 2; }
done

ab_a() { AGENT_BROWSER_SESSION="$browser_a" agent-browser "$@"; }
ab_b() { AGENT_BROWSER_SESSION="$browser_b" agent-browser "$@"; }

# ---------------------------------------------------------------------------
# Check/report helper. Every assertion is one Python expression recorded in
# checks.jsonl together with the implementation detail it depends on, so a
# failing line in report.json names the mechanism to inspect.
cat > "$root/vr.py" <<'PY'
import json, os, sys, time
from pathlib import Path

ART = Path(os.environ["VR_ARTIFACTS"])
SID = os.environ.get("VR_SESSION", "")
CHECKS = ART / "checks.jsonl"
VARS = ART / "vars.json"


def _vars():
    try:
        return json.loads(VARS.read_text(encoding="utf-8"))
    except Exception:
        return {}


def V(key, default=None):
    return _vars().get(key, default)


def J(name):
    try:
        return json.loads((ART / name).read_text(encoding="utf-8"))
    except Exception as exc:
        return {"_read_error": f"{type(exc).__name__}: {exc}"}


def S(name):
    try:
        return (ART / (name + ".status")).read_text(encoding="utf-8").strip()
    except Exception as exc:
        return f"read_error: {exc}"


def R(name):
    payload = J(name)
    if isinstance(payload, dict) and payload.get("success") is True and isinstance(payload.get("data"), dict):
        return payload["data"].get("result")
    return None


def items(name):
    payload = J(name)
    value = payload.get("items") if isinstance(payload, dict) else None
    return value if isinstance(value, list) else []


def byid(name):
    return {it.get("id"): it for it in items(name) if isinstance(it, dict)}


def live(name):
    return {k: v for k, v in byid(name).items() if not v.get("deleted")}


def tombs(name):
    return {k: v for k, v in byid(name).items() if v.get("deleted") is True}


def only_live(name):
    values = list(live(name).values())
    return values[0] if len(values) == 1 else {}


def rev(name):
    payload = J(name)
    value = payload.get("rev") if isinstance(payload, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not float(value).is_integer():
        return None
    return int(value)


def shape_ok(name):
    payload = J(name)
    return isinstance(payload, dict) and payload.get("ok") is True and rev(name) is not None and isinstance(payload.get("items"), list)


def norm(name):
    return sorted(json.dumps(it, sort_keys=True) for it in items(name))


def row(name):
    payload = J(name)
    rows = payload.get("sessions") if isinstance(payload, dict) else None
    for candidate in rows or []:
        if isinstance(candidate, dict) and candidate.get("session_id") == SID:
            return candidate
    return {}


def row_rev(name):
    value = row(name).get("review_comments_rev")
    return None if value is None else float(value)


def increasing(seq):
    return bool(seq) and all(isinstance(x, int) for x in seq) and all(b > a for a, b in zip(seq, seq[1:]))


def ws(text):
    return " ".join(str(text or "").split())


def shows(r, text):
    if not isinstance(r, dict):
        return False
    return any(ws(text) == ws(t) for t in (r.get("cards") or []) + (r.get("panel") or []))


def pill_n(r, n):
    return isinstance(r, dict) and r.get("activeSession") == SID and r.get("pillVisible") is True \
        and r.get("label") == f"{n} comment{'' if n == 1 else 's'}"


def pill_gone(r):
    return isinstance(r, dict) and r.get("activeSession") == SID and r.get("pillHidden") is True \
        and not r.get("cards") and not r.get("markers")


def page_errors(name):
    payload = J(name)
    data = payload.get("data") if isinstance(payload, dict) else None
    return data.get("errors") if isinstance(data, dict) else None


def store_entry(name):
    payload = J(name)
    sessions = payload.get("sessions") if isinstance(payload, dict) else None
    return sessions.get(SID) if isinstance(sessions, dict) else None


def item(ident, comment, quote="api fixture quote"):
    return {"id": ident, "source": "transcript", "path": None, "displayPath": None, "kind": "message",
            "anchor": {"passages": [{"messageId": "api-fixture-message", "historyCursor": "", "timestamp": None,
                                     "exact": quote, "prefix": "", "suffix": "",
                                     "startOffset": 0, "endOffset": len(quote)}]},
            "quote": quote, "location": None, "comment": comment, "createdAt": int(time.time() * 1000)}


def comment_spec(spec):
    return "c" * int(spec[5:]) if spec.startswith("@len:") else spec


def env():
    scope = {k: v for k, v in globals().items() if not k.startswith("_")}
    name = os.environ.get("VR_R")
    scope["r"] = R(name) if name else None
    return scope


def evaluate(expr):
    try:
        return eval(expr, env()), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def append(record):
    with CHECKS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def records():
    if not CHECKS.exists():
        return []
    return [json.loads(line) for line in CHECKS.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv):
    cmd = argv[0]
    if cmd in ("check", "require"):
        phase, name, expr, depends = argv[1:5]
        value, error = evaluate(expr)
        ok = bool(value) and error is None
        append({"kind": "check", "phase": phase, "name": name, "pass": ok, "depends": depends, "expr": expr, "error": error})
        print(f"{'PASS' if ok else 'FAIL'} {phase}.{name}" + (f" ({error})" if error else ""), file=sys.stderr)
        return 0 if ok or cmd == "check" else 1
    if cmd == "observe":
        phase, name, expr = argv[1:4]
        value, error = evaluate(expr)
        append({"kind": "observe", "phase": phase, "name": name, "value": value, "error": error})
        return 0
    if cmd == "truth":
        value, error = evaluate(argv[1])
        return 0 if value and error is None else 1
    if cmd == "get":
        value, error = evaluate(argv[1])
        if error:
            print(error, file=sys.stderr)
            return 1
        print(value if isinstance(value, str) else json.dumps(value))
        return 0
    if cmd == "setvar":
        data = _vars()
        try:
            data[argv[1]] = json.loads(argv[2])
        except ValueError:
            data[argv[1]] = argv[2]
        VARS.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return 0
    if cmd == "body":
        kind = argv[1]
        if kind == "upsert":
            ops = [{"op": "upsert", "item": item(argv[2], comment_spec(argv[3]))}]
        elif kind == "delete":
            ops = [{"op": "delete", "id": ident} for ident in argv[2:]]
        elif kind == "edit-from":
            source = byid(argv[2]).get(argv[3])
            if not isinstance(source, dict):
                print(f"edit-from: id {argv[3]} not in {argv[2]}", file=sys.stderr)
                return 1
            edited = {k: v for k, v in source.items() if k not in ("updated_ts", "deleted", "rev", "order", "sessionId")}
            edited["comment"] = argv[4]
            ops = [{"op": "upsert", "item": edited}]
        else:
            print(f"unknown body kind {kind}", file=sys.stderr)
            return 2
        print(json.dumps({"ops": ops}))
        return 0
    if cmd == "phase-pass":
        rows = [r for r in records() if r["kind"] == "check" and r["phase"] == argv[1]]
        return 0 if rows and all(r["pass"] for r in rows) else 1
    if cmd == "report":
        abort = argv[1] if len(argv) > 1 and argv[1] else None
        rows = records()
        checks = [r for r in rows if r["kind"] == "check"]
        report = {
            "pass": bool(checks) and all(r["pass"] for r in checks) and abort is None,
            "aborted": abort,
            "failed": [f"{r['phase']}.{r['name']}: depends on {r['depends']}" for r in checks if not r["pass"]],
            "checks": checks,
            "observations": {f"{r['phase']}.{r['name']}": r.get("value") if r.get("error") is None else {"error": r["error"]}
                             for r in rows if r["kind"] == "observe"},
            "vars": _vars(),
            "artifacts": str(ART),
        }
        (ART / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        passed = sum(r["pass"] for r in checks)
        print(f"{passed}/{len(checks)} checks passed" + (f"; aborted: {abort}" if abort else ""))
        for line in report["failed"]:
            print(f"  FAILED {line}")
        return 0 if report["pass"] else 1
    print(f"unknown command {cmd}", file=sys.stderr)
    return 2


sys.exit(main(sys.argv[1:]))
PY

vr() { VR_ARTIFACTS="$artifacts" VR_SESSION="${session_id:-}" python3 "$root/vr.py" "$@"; }
jsstr() { python3 -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$1"; }
now_ms() { python3 -c 'import time; print(int(time.time() * 1000))'; }
elapsed_since() { awk -v s="$1" -v n="$(date +%s.%N)" 'BEGIN { printf "%.2f", n - s }'; }

capture_container_diagnostics() {
  "${docker[@]}" logs "$container" > "$artifacts/server-container.log" 2>&1 || true
  "${docker[@]}" exec "$container" sh -lc '
    printf "HOME=%s\n" "$HOME"
    printf -- "--- server.pid ---\n"; cat "$HOME/server.pid" 2>/dev/null || true
    printf -- "--- server.log (tail) ---\n"; tail -n 120 "$HOME/server.log" 2>/dev/null || true
    printf -- "--- socks ---\n"
    find "$HOME/.local/share/codoxear/socks" -maxdepth 1 -type f -name "*.json" -printf "%p\n" 2>/dev/null
    printf -- "--- review_comments.json ---\n"
    cat "$HOME/.local/share/codoxear/review_comments.json" 2>/dev/null || true
  ' > "$artifacts/isolation-and-review-comments.txt" 2>&1 || true
  "${docker[@]}" exec "$container" sh -lc 'cat "$HOME/pi-bootstrap.log" "$HOME/broker.log" "$HOME/fixture_provider.out" "$HOME/fixture_provider.log"' \
    > "$artifacts/pi-broker-provider.log" 2>&1 || true
  # The container may already be dead (bootstrap/broker failure): HOME is a
  # bind mount, so keep host-side copies before $root is removed.
  local name
  for name in pi-bootstrap.log broker.log server.log fixture_provider.out fixture_provider.log .local/share/codoxear/review_comments.json; do
    cp "$home_dir/$name" "$artifacts/home-$(basename "$name")" 2>/dev/null || true
  done
}

cleanup() {
  capture_container_diagnostics
  ab_a close >/dev/null 2>&1 || true
  ab_b close >/dev/null 2>&1 || true
  "${docker[@]}" rm -f "$container" >/dev/null 2>&1 || true
  "${docker[@]}" rmi "$image" >/dev/null 2>&1 || true
  /bin/rm -rf "$root" 2>/dev/null || sudo /bin/rm -rf "$root"
  echo "artifacts=$artifacts report=$artifacts/report.json" >&2
}
trap cleanup EXIT

ui_started=0
fail() {
  echo "FAIL: $*" >&2
  if [[ "$ui_started" == "1" ]]; then
    ab_a screenshot --full "$artifacts/failure-a.png" >/dev/null 2>&1 || true
    ab_b screenshot --full "$artifacts/failure-b.png" >/dev/null 2>&1 || true
  fi
  vr report "$*" || true
  exit 1
}

# api METHOD JAR PATH NAME [BODYFILE] -> $artifacts/NAME.json + NAME.status
api() {
  local method="$1" jar="$2" path="$3" name="$4" body="${5:-}" code
  local -a args=(-sS -X "$method" -o "$artifacts/$name.json" -w '%{http_code}')
  [[ "$jar" == "none" ]] || args+=(-b "$jar")
  [[ -z "$body" ]] || args+=(-H 'Content-Type: application/json' --data-binary @"$body")
  code="$(curl "${args[@]}" "http://127.0.0.1:${port}${path}" 2>"$artifacts/$name.curl-err")" || code="curl-error"
  printf '%s\n' "$code" > "$artifacts/$name.status"
}

# poll_api NAME METHOD JAR PATH PYEXPR TIMEOUT STEP -- refetch until PYEXPR holds.
poll_api() {
  local name="$1" method="$2" jar="$3" path="$4" expr="$5" timeout="$6" step="$7" start
  start="$(date +%s.%N)"
  while :; do
    api "$method" "$jar" "$path" "$name"
    if vr truth "$expr"; then POLL_ELAPSED="$(elapsed_since "$start")"; return 0; fi
    if awk -v s="$start" -v n="$(date +%s.%N)" -v t="$timeout" 'BEGIN { exit !(n - s >= t) }'; then
      POLL_ELAPSED="$(elapsed_since "$start")"; return 1
    fi
    sleep "$step"
  done
}

# poll_ui BROWSER_FN NAME JS PYEXPR TIMEOUT STEP -- PYEXPR sees the eval result as `r`.
poll_ui() {
  local fn="$1" name="$2" js="$3" expr="$4" timeout="$5" step="$6" start
  start="$(date +%s.%N)"
  while :; do
    "$fn" eval "$js" --json > "$artifacts/$name.json" 2>&1 || true
    if VR_R="$name.json" vr truth "$expr"; then POLL_ELAPSED="$(elapsed_since "$start")"; return 0; fi
    if awk -v s="$start" -v n="$(date +%s.%N)" -v t="$timeout" 'BEGIN { exit !(n - s >= t) }'; then
      POLL_ELAPSED="$(elapsed_since "$start")"; return 1
    fi
    sleep "$step"
  done
}

wait_for_server() {
  for _ in $(seq 1 120); do
    if [[ "$(curl -sS -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/api/me" 2>/dev/null || true)" == "401" ]]; then
      return 0
    fi
    sleep 1
  done
  return 1
}

# Stop only the server process (exact PID recorded at launch) and start a
# fresh one with the same environment; the broker and Pi stay alive.
restart_server_in_container() {
  "${docker[@]}" exec "$container" sh -c '
    set -eu
    pid="$(cat "$HOME/server.pid")"
    kill "$pid"
    i=0
    while kill -0 "$pid" 2>/dev/null && [ "$i" -lt 150 ]; do sleep 0.2; i=$((i+1)); done
    if kill -0 "$pid" 2>/dev/null; then kill -9 "$pid"; sleep 1; fi
    cd /workspace
    export PYTHONPATH=/workspace
    nohup python3 -m codoxear.server >>"$HOME/server.log" 2>&1 &
    echo $! >"$HOME/server.pid"
  ' || return 1
  wait_for_server
}

wait_for_pi_session() { # NAME
  poll_api "$1" GET "$root/cookiesA.txt" /api/sessions \
    'any(isinstance(r, dict) and r.get("agent_backend") == "pi" and isinstance(r.get("session_id"), str) for r in (J("'"$1"'.json").get("sessions") or []))' \
    120 1
}

read_store_file() { # NAME
  "${docker[@]}" exec "$container" sh -c 'cat "$HOME/.local/share/codoxear/review_comments.json" 2>/dev/null || printf "{\"_missing\": true}"' \
    > "$artifacts/$1.json" 2>&1 || true
}

# ---------------------------------------------------------------------------
# Browser-side probes. SCROLL/SELECT are the comment-UI recipe proven in
# .memory/tasks/2026-12-01-comment-text-order/verification/verify.py; the
# quote is passed as an argument, never hardcoded.
scroll_fn="$(cat <<'JS'
(text) => {
  const rows = [...document.querySelectorAll('.msg-row[data-role=assistant] .md')];
  for (const row of rows) {
    const w = document.createTreeWalker(row, NodeFilter.SHOW_TEXT);
    let n;
    while ((n = w.nextNode())) {
      if (n.nodeValue.indexOf(text) < 0) continue;
      n.parentElement.scrollIntoView({block: 'center'});
      return true;
    }
  }
  return false;
}
JS
)"
select_fn="$(cat <<'JS'
(text) => {
  const rows = [...document.querySelectorAll('.msg-row[data-role=assistant] .md')];
  for (const row of rows) {
    const w = document.createTreeWalker(row, NodeFilter.SHOW_TEXT);
    let n;
    while ((n = w.nextNode())) {
      const i = n.nodeValue.indexOf(text);
      if (i < 0) continue;
      n.parentElement.scrollIntoView({block: 'center'});
      const r = document.createRange();
      r.setStart(n, i); r.setEnd(n, i + text.length);
      const s = getSelection(); s.removeAllRanges(); s.addRange(r);
      n.parentElement.dispatchEvent(new PointerEvent('pointerup', {bubbles: true}));
      return r.getBoundingClientRect().toJSON();
    }
  }
  return null;
}
JS
)"
# Assistant prose actually rendered, plus a quote cut from one text node at a
# word boundary (a prefix of that node, so SELECT's indexOf finds it).
transcript_js="$(cat <<'JS'
(() => {
  const bodies = Array.from(document.querySelectorAll('.msg-row[data-role=assistant] .md'));
  const texts = bodies.map((b) => (b.textContent || '').trim());
  let best = '';
  for (const body of bodies) {
    const walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) {
      const value = (node.nodeValue || '').trim();
      if (value.length > best.length) best = value;
    }
  }
  let quote = null;
  if (best) {
    let cut = Math.min(best.length, 72);
    if (best.length > 72) {
      const space = best.slice(0, 73).lastIndexOf(' ');
      if (space >= 24) cut = space;
    }
    quote = best.slice(0, cut).trim();
  }
  return { count: bodies.length, nonEmpty: texts.filter(Boolean).length, texts, quote };
})()
JS
)"
# Review surfaces: tray pill (store-driven count), margin cards in #pcLayer
# (gutter mode), markers (narrow mode). With no cards, the panel is opened and
# closed through its own trigger so its store-rendered text is read.
probe_js="$(cat <<'JS'
(() => {
  const btn = document.querySelector('#pcReviewBtn');
  const pill = btn ? btn.closest('.pcReviewPill') : null;
  const label = btn && btn.lastElementChild ? btn.lastElementChild.textContent : null;
  const pillVisible = Boolean(pill && !pill.hidden && pill.getClientRects().length > 0);
  const layer = document.querySelector('#pcLayer');
  const layerShown = Boolean(layer && layer.style.display !== 'none');
  const cards = layerShown ? Array.from(layer.querySelectorAll('.pcCard .pcCardText'), (n) => n.textContent) : [];
  const markers = layerShown ? layer.querySelectorAll('.pcMarker').length : 0;
  let panel = Array.from(document.querySelectorAll('.pcPanel .pcCardText'), (n) => n.textContent);
  let panelSnapshot = false;
  if (!cards.length && pillVisible && btn && !document.querySelector('.pcPanel')) {
    btn.click();
    panel = Array.from(document.querySelectorAll('.pcPanel .pcCardText'), (n) => n.textContent);
    panelSnapshot = true;
    if (document.querySelector('.pcPanel')) btn.click();
  }
  const active = document.querySelector('#sessions .session.active');
  return { pillVisible, pillHidden: pill ? pill.hidden : null, label, cards, markers, panel, panelSnapshot,
           activeSession: active ? active.dataset.sessionId : null, visibility: document.visibilityState };
})()
JS
)"
panel_text_js='Array.from(document.querySelectorAll(".pcPanel .pcCardText"), (n) => n.textContent)'
chip_js='Boolean(document.querySelector(".pcChip"))'
box_js='Boolean(document.querySelector(".pcBox"))'
storage_js="$(cat <<'JS'
(() => {
  const keys = Object.keys(localStorage).filter((k) => k.startsWith('codoxear.reviewComments'));
  return { keys, values: Object.fromEntries(keys.map((k) => [k, localStorage.getItem(k)])) };
})()
JS
)"

# ---------------------------------------------------------------------------
# Container HOME: self-contained Pi config pointing at the in-container
# fixture provider. No host Pi credentials are copied.
mkdir -p "$home_dir/.pi/agent" "$home_dir/.local/share"
cat > "$home_dir/.pi/agent/models.json" <<JSON
{"providers":{"fixture":{"baseUrl":"http://127.0.0.1:${provider_port}/v1","apiKey":"fixture-key","api":"openai-completions","models":[{"id":"fixture-1","reasoning":false,"contextWindow":100000,"maxTokens":4096,"input":["text"]}]}}}
JSON
cat > "$home_dir/.pi/agent/settings.json" <<'JSON'
{"defaultProvider":"fixture","defaultModel":"fixture-1","retry":{"enabled":false},"quietStartup":true}
JSON
# Streaming provider (pattern of SLOW_PROVIDER_SOURCE in
# scripts/docker_undelivered_send_verify.py, DELAY 0): OpenAI chat-completion
# SSE chunks carrying one substantive sentence.
cat > "$home_dir/fixture_provider.py" <<'PY'
import json, re, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
DELAY = 0.0
REPLY = ("Full jitter picks a uniform random delay between zero and the capped exponential value, "
         "which spreads retries across the window.")
LOG = open(sys.argv[2], "a", buffering=1)
def note(event, **extra):
    LOG.write(json.dumps({"ts": time.time(), "event": event, **extra}) + "\n")
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        body = b'{"ok":true}'
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        note("request", path=self.path, bytes=len(raw))
        time.sleep(DELAY)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close"); self.end_headers()
        def chunk(delta, finish=None, usage=None, choices=True):
            obj = {"id": "chatcmpl-fixture", "object": "chat.completion.chunk", "created": int(time.time()), "model": "fixture-1",
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if choices else []}
            if usage: obj["usage"] = usage
            self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode()); self.wfile.flush()
        chunk({"role": "assistant", "content": ""})
        for piece in re.findall(r"\S+\s*", REPLY):
            chunk({"content": piece})
        chunk({}, finish="stop")
        chunk({}, usage={"prompt_tokens": 12, "completion_tokens": 24, "total_tokens": 36}, choices=False)
        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        note("response_sent")
        self.close_connection = True
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
PY
chmod -R a+rwX "$home_dir"

# ---- Build context from the WORKING TREE (tracked files at their current
# working-tree state + untracked non-ignored files, minus local-only dirs).
build_context="$root/build-context"
mkdir -p "$build_context/docker"
git -C "$repo_root" ls-files -z --cached --others --exclude-standard | python3 -c '
import sys
skip = (b".memory/", b"review/")
parts = sys.stdin.buffer.read().split(b"\0")
keep = [p for p in parts if p and not p.startswith(skip)]
sys.stdout.buffer.write(b"\0".join(keep) + b"\0")
' > "$root/context-files.nul"
tar --null --no-recursion --ignore-failed-read -C "$repo_root" -T "$root/context-files.nul" -cf "$root/context.tar"
tar -C "$build_context" -xf "$root/context.tar"
install -m 644 "$repo_root/docker/verify.Dockerfile" "$build_context/docker/verify.Dockerfile"
git -C "$repo_root" status --short > "$artifacts/worktree-status.txt" 2>&1 || true
# Rebuild the browser bundle from the working-tree ESM source INTO THE CONTEXT
# ONLY (same invocation as scripts/deploy.sh). The checkout stays untouched.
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
  --env PYTHONPATH=/workspace \
  --env PYTHONDONTWRITEBYTECODE=1 \
  --env PI_OFFLINE=1 \
  --env TERM=xterm-256color \
  --env FIXTURE_PROVIDER_PORT="$provider_port" \
  --mount "type=bind,src=$home_dir,dst=/home/tester" \
  --workdir /workspace \
  "$image" bash -c '
    set -eu
    cd /workspace
    export PYTHONPATH=/workspace
    python3 "$HOME/fixture_provider.py" "$FIXTURE_PROVIDER_PORT" "$HOME/fixture_provider.log" >"$HOME/fixture_provider.out" 2>&1 &
    echo $! >"$HOME/provider.pid"
    for _ in $(seq 1 75); do
      if python3 -c "import os, urllib.request; urllib.request.urlopen(\"http://127.0.0.1:%s/v1/health\" % os.environ[\"FIXTURE_PROVIDER_PORT\"], timeout=1).read()" 2>/dev/null; then break; fi
      sleep 0.2
    done
    pi --offline --no-extensions --no-skills --no-prompt-templates --no-context-files \
      --session-id docker-review-sync-session -p "Explain full jitter in one sentence." \
      >"$HOME/pi-bootstrap.log" 2>&1 || true
    session_log="$(find "$HOME/.pi/agent/sessions" -type f -name "*docker-review-sync-session.jsonl" -print -quit)"
    test -n "$session_log"
    CODEX_WEB_AGENT_BACKEND=pi CODEX_WEB_OWNER=web PI_BIN=pi PI_OFFLINE=1 \
      codoxear-broker --cwd /workspace -- \
        --offline --no-extensions --no-skills --no-prompt-templates --no-context-files \
        --session "$session_log" >"$HOME/broker.log" 2>&1 &
    for _ in $(seq 1 120); do
      meta="$(find "$HOME/.local/share/codoxear/socks" -maxdepth 1 -type f -name "*.json" -print -quit 2>/dev/null || true)"
      if test -n "$meta" && grep -Eq "\"session_id\"[[:space:]]*:[[:space:]]*\"[^\"]+\"" "$meta"; then break; fi
      sleep 1
    done
    test -n "${meta:-}" && grep -Eq "\"session_id\"[[:space:]]*:[[:space:]]*\"[^\"]+\"" "$meta"
    # Server runs as a restartable background process (exact PID recorded);
    # the container itself just stays alive.
    python3 -m codoxear.server >"$HOME/server.log" 2>&1 &
    echo $! >"$HOME/server.pid"
    exec sleep infinity
  ' > "$artifacts/container-id.txt" || fail "container start failed"

wait_for_server || fail "isolated server did not become reachable (see pi-broker-provider.log: bootstrap or broker failed)"

# The fixture's precondition: Pi's bootstrap turn produced a real assistant reply.
"${docker[@]}" exec -i "$container" python3 - > "$artifacts/bootstrap-transcript.json" 2>&1 <<'PY' || true
import json, pathlib
root = pathlib.Path.home() / ".pi/agent/sessions"
logs = sorted(root.rglob("*docker-review-sync-session.jsonl"))
texts = []
for log in logs[:1]:
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        msg = row.get("message") if isinstance(row, dict) else None
        if isinstance(msg, dict) and row.get("type") == "message" and msg.get("role") == "assistant":
            for part in msg.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "text" and str(part.get("text") or "").strip():
                    texts.append(part["text"])
print(json.dumps({"logs": [str(p) for p in logs], "assistant_texts": texts}))
PY
vr require setup bootstrap_assistant_reply \
  'len(J("bootstrap-transcript.json").get("assistant_texts") or []) > 0' \
  "fixture: in-container streaming provider + Pi bootstrap turn (not product code)" \
  || fail "Pi bootstrap produced no assistant reply; see bootstrap-transcript.json and pi-broker-provider.log"

curl -sS -c "$root/cookiesA.txt" -H 'Content-Type: application/json' \
  --data "$(python3 -c 'import json, sys; print(json.dumps({"password": sys.argv[1]}))' "$password")" \
  "http://127.0.0.1:${port}/api/login" > "$artifacts/loginA.json" || fail "API login (client A) failed"
curl -sS -c "$root/cookiesB.txt" -H 'Content-Type: application/json' \
  --data "$(python3 -c 'import json, sys; print(json.dumps({"password": sys.argv[1]}))' "$password")" \
  "http://127.0.0.1:${port}/api/login" > "$artifacts/loginB.json" || fail "API login (client B) failed"
wait_for_pi_session api-00-sessions-initial || fail "Pi broker session did not appear in /api/sessions"

session_id="$(vr get 'next(r["session_id"] for r in J("api-00-sessions-initial.json")["sessions"] if isinstance(r, dict) and r.get("agent_backend") == "pi" and isinstance(r.get("session_id"), str))')" \
  || fail "could not pick the Pi session id"
printf '%s\n' "$session_id" > "$artifacts/session-id.txt"
vr setvar session_id "$session_id"
jarA="$root/cookiesA.txt"
jarB="$root/cookiesB.txt"
rc_path="/api/sessions/${session_id}/review-comments"

# ============================ API PHASE ============================
tag="$(date +%s)"
a1="api-a1-${tag}"
b1="api-b1-${tag}"
ghost="api-never-seen-${tag}"
boundary="api-boundary-${tag}"
oversize="api-oversize-${tag}"
vr setvar a1 "$a1"; vr setvar b1 "$b1"; vr setvar ghost "$ghost"; vr setvar boundary "$boundary"; vr setvar oversize "$oversize"
printf '%s\n' '{"ops":[]}' > "$root/body-empty-ops.json"

# Auth / unknown session.
api GET none "$rc_path" api-01-unauth-get
api POST none "$rc_path" api-02-unauth-post "$root/body-empty-ops.json"
api GET "$jarA" "/api/sessions/no-such-session/review-comments" api-03-unknown-get
vr body upsert "unknown-session-item" "x" > "$root/body-unknown.json"
api POST "$jarA" "/api/sessions/no-such-session/review-comments" api-04-unknown-post "$root/body-unknown.json"
vr check api unauth_get_401 'S("api-01-unauth-get") == "401"' "GET route calls require_auth before any work"
vr check api unauth_post_401 'S("api-02-unauth-post") == "401"' "POST route calls require_auth before any work"
vr check api unknown_session_get_404 'S("api-03-unknown-get") == "404"' "GET resolves the session (KeyError -> 404)"
vr check api unknown_session_post_404 'S("api-04-unknown-post") == "404"' "POST resolves the session before applying ops"

# Untouched session.
api GET "$jarA" "$rc_path" api-05-untouched-get
api GET "$jarA" /api/sessions api-06-untouched-sessions
vr check api untouched_get_empty_rev0 'S("api-05-untouched-get") == "200" and shape_ok("api-05-untouched-get.json") and rev("api-05-untouched-get.json") == 0 and items("api-05-untouched-get.json") == []' \
  "store public_state default {rev:0, items:[]} for a session with no entry"
vr check api untouched_row_rev_zero 'row("api-06-untouched-sessions.json") != {} and float(row("api-06-untouched-sessions.json").get("review_comments_rev", 0.0)) == 0.0' \
  "session_listing facts: review_comments_rev defaults to 0.0"
vr observe api untouched_row_has_field '"review_comments_rev" in row("api-06-untouched-sessions.json")'

# Client A upserts a1.
t0="$(now_ms)"
vr setvar t0_ms "$t0"
vr body upsert "$a1" "comment a1 from client A" > "$root/body-a1.json"
api POST "$jarA" "$rc_path" api-07-upsert-a1 "$root/body-a1.json"
vr setvar t1_ms "$(now_ms)"
api GET "$jarB" "$rc_path" api-08-get-after-a1
vr check api upsert_a1_ok 'S("api-07-upsert-a1") == "200" and shape_ok("api-07-upsert-a1.json") and V("a1") in live("api-07-upsert-a1.json")' \
  "POST upsert path + {ok, rev, items} response shape"
vr check api upsert_a1_echo 'live("api-07-upsert-a1.json").get(V("a1"), {}).get("comment") == "comment a1 from client A" and live("api-07-upsert-a1.json").get(V("a1"), {}).get("quote") == "api fixture quote" and isinstance(live("api-07-upsert-a1.json").get(V("a1"), {}).get("createdAt"), int) and float(live("api-07-upsert-a1.json").get(V("a1"), {}).get("updated_ts") or 0) > 0' \
  "upsert stores the contract fields verbatim and stamps updated_ts server-side"
vr check api rev_is_ms_clock 'rev("api-07-upsert-a1.json") is not None and V("t0_ms") - 5000 <= rev("api-07-upsert-a1.json") <= V("t1_ms") + 5000' \
  "rev = max(int(now*1000), prev+1): a millisecond hybrid logical clock, never a bare counter"
vr check api get_matches_post_after_a1 'S("api-08-get-after-a1") == "200" and rev("api-08-get-after-a1.json") == rev("api-07-upsert-a1.json") and norm("api-08-get-after-a1.json") == norm("api-07-upsert-a1.json")' \
  "GET returns the same complete set and rev as the last write's response"

# Client B upserts a DIFFERENT id: item-level merge must keep a1.
vr body upsert "$b1" "comment b1 from client B" > "$root/body-b1.json"
api POST "$jarB" "$rc_path" api-09-upsert-b1 "$root/body-b1.json"
api GET "$jarA" "$rc_path" api-10-get-after-b1
vr check api core_b1_upsert_keeps_a1_in_response 'S("api-09-upsert-b1") == "200" and {V("a1"), V("b1")} <= set(live("api-09-upsert-b1.json"))' \
  "item-level upsert merges into the stored set (a whole-list replace drops a1)"
vr check api core_both_live_for_client_a 'S("api-10-get-after-b1") == "200" and {V("a1"), V("b1")} <= set(live("api-10-get-after-b1.json")) and norm("api-10-get-after-b1.json") == norm("api-09-upsert-b1.json")' \
  "item-level merge persisted; GET equals the authoritative post-write set"
poll_api api-11-sessions-after-b1 GET "$jarA" /api/sessions \
  'row_rev("api-11-sessions-after-b1.json") == float(rev("api-09-upsert-b1.json") or -1)' 6 1 || true
vr check api row_rev_tracks_write 'row_rev("api-11-sessions-after-b1.json") == float(rev("api-09-upsert-b1.json") or -1)' \
  "session_listing row build carries review_comments_rev = stored rev"

# Delete a1 -> tombstone; b1 survives.
vr body delete "$a1" > "$root/body-del-a1.json"
api POST "$jarB" "$rc_path" api-12-delete-a1 "$root/body-del-a1.json"
vr check api delete_leaves_tombstone 'S("api-12-delete-a1") == "200" and V("a1") in tombs("api-12-delete-a1.json") and V("b1") in live("api-12-delete-a1.json")' \
  "delete op keeps a {id, deleted:true} tombstone in the returned complete set"

# Resurrect a1 with a later upsert.
vr body upsert "$a1" "comment a1 resurrected" > "$root/body-a1-again.json"
api POST "$jarA" "$rc_path" api-13-resurrect-a1 "$root/body-a1-again.json"
vr check api upsert_resurrects_tombstone 'S("api-13-resurrect-a1") == "200" and live("api-13-resurrect-a1.json").get(V("a1"), {}).get("comment") == "comment a1 resurrected" and (rev("api-13-resurrect-a1.json") or 0) > (rev("api-12-delete-a1.json") or 0) and float(live("api-13-resurrect-a1.json").get(V("a1"), {}).get("updated_ts") or 0) >= float(live("api-10-get-after-b1.json").get(V("a1"), {}).get("updated_ts") or 0)' \
  "upsert replaces a tombstone by id (last writer wins) and bumps rev"

# Delete of an id the server never saw still writes a tombstone.
vr body delete "$ghost" > "$root/body-del-ghost.json"
api POST "$jarA" "$rc_path" api-14-delete-unknown "$root/body-del-ghost.json"
vr check api delete_unknown_writes_tombstone 'S("api-14-delete-unknown") == "200" and V("ghost") in tombs("api-14-delete-unknown.json")' \
  "delete of an unknown id writes a tombstone (pre-sync local deletes stay deleted)"

# Limits: 64000-char comment accepted, 64001 rejected with 413.
vr body upsert "$boundary" "@len:64000" > "$root/body-boundary.json"
api POST "$jarA" "$rc_path" api-15-boundary "$root/body-boundary.json"
vr check api comment_64000_accepted 'S("api-15-boundary") == "200" and V("boundary") in live("api-15-boundary.json")' \
  "comment limit is exactly 64000 characters (413 is not a lower generic cap)"
api GET "$jarA" "$rc_path" api-16-before-rejections
vr body upsert "$oversize" "@len:64001" > "$root/body-oversize.json"
api POST "$jarA" "$rc_path" api-17-oversize "$root/body-oversize.json"
vr check api comment_over_limit_413 'S("api-17-oversize") == "413"' "comment > 64000 chars -> ValueError -> 413 with a message"

# Malformed bodies -> 400.
printf '%s' 'this is not json' > "$root/body-m-nonjson.json"
printf '%s\n' '{}' > "$root/body-m-noops.json"
printf '%s\n' '{"ops":"upsert"}' > "$root/body-m-opsnotlist.json"
printf '%s\n' '{"ops":[{"op":"frobnicate","id":"x1"}]}' > "$root/body-m-unknownop.json"
printf '%s\n' '{"ops":[{"op":"upsert"}]}' > "$root/body-m-noitem.json"
printf '%s\n' '{"ops":[{"op":"upsert","item":{"id":"bad id with spaces","anchor":{},"comment":"x"}}]}' > "$root/body-m-badid.json"
api POST "$jarA" "$rc_path" api-18-malformed-nonjson "$root/body-m-nonjson.json"
api POST "$jarA" "$rc_path" api-19-malformed-noops "$root/body-m-noops.json"
api POST "$jarA" "$rc_path" api-20-malformed-opsnotlist "$root/body-m-opsnotlist.json"
api POST "$jarA" "$rc_path" api-21-malformed-unknownop "$root/body-m-unknownop.json"
api POST "$jarA" "$rc_path" api-22-malformed-noitem "$root/body-m-noitem.json"
api POST "$jarA" "$rc_path" api-23-badid "$root/body-m-badid.json"
vr check api malformed_nonjson_400 'S("api-18-malformed-nonjson") == "400"' "POST reads its body through read_json_body (invalid JSON -> BadRequestError)"
vr check api malformed_missing_ops_400 'S("api-19-malformed-noops") == "400"' "ops is required and must be an array"
vr check api malformed_ops_not_list_400 'S("api-20-malformed-opsnotlist") == "400"' "ops must be an array (structure error, not a size error)"
vr check api malformed_unknown_op_400 'S("api-21-malformed-unknownop") == "400"' "only upsert/delete ops are accepted"
vr check api malformed_upsert_without_item_400 'S("api-22-malformed-noitem") == "400"' "upsert requires an item object"
vr observe api invalid_id_charset_status 'S("api-23-badid")'
api GET "$jarA" "$rc_path" api-25-after-rejections
vr check api rejected_writes_change_nothing 'rev("api-25-after-rejections.json") == rev("api-16-before-rejections.json") and norm("api-25-after-rejections.json") == norm("api-16-before-rejections.json") and V("oversize") not in byid("api-25-after-rejections.json")' \
  "validation happens before mutation: a 400/413 neither bumps rev nor stores anything"
# An empty ops list is not a rejection; the contract leaves it open (observed only).
api POST "$jarA" "$rc_path" api-24-empty-ops "$root/body-empty-ops.json"
vr observe api empty_ops_status_and_rev '[S("api-24-empty-ops"), rev("api-24-empty-ops.json"), rev("api-25-after-rejections.json")]'

# Clean up for the UI phase with one multi-op write: tombstone every live
# API item so the session shows zero live comments.
vr body delete "$a1" "$b1" "$boundary" > "$root/body-cleanup.json"
api POST "$jarB" "$rc_path" api-26-cleanup "$root/body-cleanup.json"
vr check api multi_op_delete_tombstones_all 'S("api-26-cleanup") == "200" and live("api-26-cleanup.json") == {} and {V("a1"), V("b1"), V("boundary"), V("ghost")} <= set(tombs("api-26-cleanup.json"))' \
  "several ops in one request apply atomically; tombstones are kept forever"
vr check api rev_strictly_increasing '(lambda s: increasing(s))([rev(n) for n in ("api-07-upsert-a1.json", "api-09-upsert-b1.json", "api-12-delete-a1.json", "api-13-resurrect-a1.json", "api-14-delete-unknown.json", "api-15-boundary.json", "api-26-cleanup.json")])' \
  "every successful write advances the per-session HLC rev"
poll_api api-27-sessions-final GET "$jarA" /api/sessions \
  'row_rev("api-27-sessions-final.json") == float(rev("api-26-cleanup.json") or -1)' 6 1 || true
vr check api row_rev_tracks_final_write 'row_rev("api-27-sessions-final.json") == float(rev("api-26-cleanup.json") or -1)' \
  "listing row review_comments_rev follows every write"
vr setvar api_last_rev "$(vr get 'rev("api-26-cleanup.json")')"

vr phase-pass api || fail "API phase failed; see $artifacts/report.json"

# ============================ UI PHASE ============================
ui_started=1
app_url="http://127.0.0.1:${port}/"
card_selector="#sessions .session[data-session-id=\"${session_id}\"]"
card_present_js="Boolean(document.querySelector($(jsstr "$card_selector")))"

ui_open_login() { # BROWSER_FN TAG
  local fn="$1" t="$2"
  "$fn" open "$app_url" > "$artifacts/ui-$t-open.txt" 2>&1 || fail "context $t could not open the app"
  "$fn" set viewport 1440 900 > "$artifacts/ui-$t-viewport.txt" 2>&1 || true
  "$fn" eval "$storage_js" --json > "$artifacts/ui-$t-00-storage-before-login.json" 2>&1 || true
  "$fn" fill '#pw' "$password" > "$artifacts/ui-$t-login-fill.txt" 2>&1 || fail "context $t login form did not render"
  "$fn" click '#loginBtn' > "$artifacts/ui-$t-login-click.txt" 2>&1 || fail "context $t login click failed"
}

ui_select_session() { # BROWSER_FN TAG STEP
  local fn="$1" t="$2" step="$3"
  poll_ui "$fn" "ui-$t-$step-card" "$card_present_js" 'r is True' 30 0.5 || fail "context $t: session card never rendered"
  "$fn" click "$card_selector" > "$artifacts/ui-$t-$step-select.txt" 2>&1 || fail "context $t could not click the session card"
}

ui_reload_reselect() { # BROWSER_FN TAG STEP
  local fn="$1" t="$2" step="$3"
  "$fn" open "$app_url" > "$artifacts/ui-$t-$step-reload.txt" 2>&1 || fail "context $t reload failed"
  "$fn" set viewport 1440 900 > /dev/null 2>&1 || true
  ui_select_session "$fn" "$t" "$step"
}

# Create a comment through the real selection UI (verify.py recipe).
ui_save_comment() { # BROWSER_FN TAG QUOTE NOTE
  local fn="$1" t="$2" quote="$3" note="$4" qjs attempt chip=no
  qjs="$(jsstr "$quote")"
  "$fn" eval "(${scroll_fn})(${qjs})" --json > "$artifacts/ui-$t-scroll.json" 2>&1 || true
  VR_R="ui-$t-scroll.json" vr truth 'r is True' || fail "context $t: quote not found in assistant prose (SCROLL)"
  sleep 0.35
  for attempt in 1 2 3; do
    "$fn" eval "(${select_fn})(${qjs})" --json > "$artifacts/ui-$t-select-$attempt.json" 2>&1 || true
    VR_R="ui-$t-select-$attempt.json" vr truth 'isinstance(r, dict)' || fail "context $t: SELECT found no range for the quote"
    if poll_ui "$fn" "ui-$t-chip-$attempt" "$chip_js" 'r is True' 2.5 0.25; then chip=yes; break; fi
    sleep 0.4
  done
  [[ "$chip" == "yes" ]] || fail "context $t: .pcChip never appeared after 3 selection attempts"
  sleep 0.15
  "$fn" click '.pcChip' > "$artifacts/ui-$t-chip-click.txt" 2>&1 || fail "context $t: .pcChip click failed"
  poll_ui "$fn" "ui-$t-box-open" "$box_js" 'r is True' 4 0.2 || fail "context $t: .pcBox did not open"
  "$fn" fill '.pcInput' "$note" > "$artifacts/ui-$t-input-fill.txt" 2>&1 || fail "context $t: .pcInput fill failed"
  "$fn" press 'Control+Enter' > "$artifacts/ui-$t-save-press.txt" 2>&1 || fail "context $t: Control+Enter press failed"
  poll_ui "$fn" "ui-$t-box-closed" "$box_js" 'r is False' 4 0.2 || fail "context $t: Ctrl+Enter did not save and close .pcBox"
}

# Real-click the tray trigger, read the panel, close it with the same trigger.
ui_panel_text() { # BROWSER_FN NAME
  local fn="$1" name="$2"
  "$fn" click '#pcReviewBtn' > "$artifacts/$name-open.txt" 2>&1 || true
  sleep 0.3
  "$fn" eval "$panel_text_js" --json > "$artifacts/$name.json" 2>&1 || true
  "$fn" click '#pcReviewBtn' > "$artifacts/$name-close.txt" 2>&1 || true
  sleep 0.2
  # A panel is a snapshot that does not re-render; never leave one open for later probes.
  "$fn" eval '(() => { if (document.querySelector(".pcPanel")) document.querySelector("#pcReviewBtn")?.click(); return !document.querySelector(".pcPanel"); })()' --json \
    > "$artifacts/$name-closed.json" 2>&1 || true
}

note_text="sync-verify comment from A $(date +%s)"
edited_text="sync-verify edit from another device $(date +%s)"
vr setvar note "$note_text"
vr setvar edited "$edited_text"

# ---- Context A: log in, select, require real assistant prose.
ui_open_login ab_a a
ui_select_session ab_a a 01
poll_ui ab_a ui-a-02-transcript "$transcript_js" 'isinstance(r, dict) and r.get("nonEmpty", 0) > 0 and bool(r.get("quote"))' 30 0.5 || true
vr require ui a_transcript_has_assistant_text 'isinstance(R("ui-a-02-transcript.json"), dict) and R("ui-a-02-transcript.json").get("nonEmpty", 0) > 0 and bool(R("ui-a-02-transcript.json").get("quote"))' \
  "fixture reply rendered as .msg-row[data-role=assistant] .md (precondition for any transcript comment)" \
  || fail "no non-empty assistant .md in context A; see ui-a-02-transcript.json"
quote="$(VR_R=ui-a-02-transcript.json vr get 'r["quote"]')"
vr setvar quote "$quote"
# Give the selection reconcile GET time to land before judging what it rendered.
sleep 2
ab_a eval "$probe_js" --json > "$artifacts/ui-a-03-initial.json" 2>&1 || true
vr check ui a_initial_shows_no_comments 'pill_gone(R("ui-a-03-initial.json"))' \
  "pull merge step 1: server tombstones from the API phase never render as comments"

# ---- A saves one comment on the selected assistant prose.
ui_save_comment ab_a a "$quote" "$note_text"
poll_ui ab_a ui-a-04-after-save "$probe_js" 'pill_n(r, 1) and shows(r, V("note"))' 5 0.25 || true
vr check ui a_pill_shows_one_comment 'pill_n(R("ui-a-04-after-save.json"), 1)' "store.add -> tray pill count"
vr check ui a_comment_text_visible 'shows(R("ui-a-04-after-save.json"), V("note"))' "margin card (.pcCardText) or tray panel renders the store item"
ui_panel_text ab_a ui-a-05-panel
vr check ui a_panel_shows_comment 'V("note") in [ws(t) for t in (R("ui-a-05-panel.json") or [])]' "tray panel lists the saved comment"
poll_api ui-srv-01-after-a-save GET "$jarB" "$rc_path" 'len(live("ui-srv-01-after-a-save.json")) == 1 and only_live("ui-srv-01-after-a-save.json").get("comment") == V("note")' 6 0.25 || true
vr check ui server_received_a_comment 'len(live("ui-srv-01-after-a-save.json")) == 1 and only_live("ui-srv-01-after-a-save.json").get("comment") == V("note") and ws(only_live("ui-srv-01-after-a-save.json").get("quote")) == ws(V("quote")) and only_live("ui-srv-01-after-a-save.json").get("source") == "transcript" and only_live("ui-srv-01-after-a-save.json").get("kind") == "message" and (rev("ui-srv-01-after-a-save.json") or 0) > V("api_last_rev")' \
  "store mutation enqueues an upsert op; the ~150 ms debounced flush POSTs it"
vr observe ui a_flush_latency_seconds "$POLL_ELAPSED"
comment_id="$(vr get 'only_live("ui-srv-01-after-a-save.json").get("id") or ""')"
vr setvar comment_id "$comment_id"
vr observe ui comment_id_shape 'V("comment_id")'

# ---- Context B: a fresh browser profile shows A's comment with no reload.
ui_open_login ab_b b
vr check ui b_profile_storage_independent 'isinstance(R("ui-b-00-storage-before-login.json"), dict) and V("note") not in json.dumps(R("ui-b-00-storage-before-login.json"))' \
  "separate agent-browser sessions = separate browser profiles (B cannot read A's localStorage)"
ui_select_session ab_b b 01
poll_ui ab_b ui-b-02-appearance "$probe_js" 'pill_n(r, 1) and shows(r, V("note"))' 15 0.5 || true
vr check ui b_shows_comment_without_reload 'pill_n(R("ui-b-02-appearance.json"), 1) and shows(R("ui-b-02-appearance.json"), V("note"))' \
  "selection change -> reconcile GET -> pull merge step 3 (take server items)"
vr observe ui b_appearance_seconds_after_select "$POLL_ELAPSED"
ui_panel_text ab_b ui-b-03-panel
vr check ui b_panel_shows_comment 'V("note") in [ws(t) for t in (R("ui-b-03-panel.json") or [])]' "B's tray panel lists the pulled comment"
ab_b screenshot --full "$artifacts/ui-b-03-cross-context-comment.png" > /dev/null 2>&1 || true

# ---- Edit propagation. The transcript surfaces (margin card, tray panel)
# carry no Edit control (only file-review cards do), so the edit is written
# the way another device's store writes it: an upsert of the same id.
api GET "$jarB" "$rc_path" ui-srv-02-before-edit
vr body edit-from ui-srv-02-before-edit.json "$comment_id" "$edited_text" > "$root/body-edit.json" || fail "could not build the edit op"
api POST "$jarB" "$rc_path" ui-srv-03-edit "$root/body-edit.json"
vr check ui wire_edit_accepted 'S("ui-srv-03-edit") == "200" and live("ui-srv-03-edit.json").get(V("comment_id"), {}).get("comment") == V("edited") and (rev("ui-srv-03-edit.json") or 0) > (rev("ui-srv-01-after-a-save.json") or 0)' \
  "upsert of an existing id replaces it (item-level LWW) and bumps rev"
poll_ui ab_a ui-a-06-edit "$probe_js" 'pill_n(r, 1) and shows(r, V("edited")) and not shows(r, V("note"))' 20 0.5 || true
vr check ui a_receives_edit_without_reload 'pill_n(R("ui-a-06-edit.json"), 1) and shows(R("ui-a-06-edit.json"), V("edited")) and not shows(R("ui-a-06-edit.json"), V("note"))' \
  "catalog row review_comments_rev > companion rev -> GET -> merge replaces the item; margin re-render keys on comment text"
vr observe ui a_edit_latency_seconds "$POLL_ELAPSED"
poll_ui ab_b ui-b-04-edit "$probe_js" 'pill_n(r, 1) and shows(r, V("edited")) and not shows(r, V("note"))' 20 0.5 || true
vr check ui b_receives_edit_without_reload 'pill_n(R("ui-b-04-edit.json"), 1) and shows(R("ui-b-04-edit.json"), V("edited")) and not shows(R("ui-b-04-edit.json"), V("note"))' \
  "same pull path in the second open context"
vr observe ui b_edit_latency_seconds "$POLL_ELAPSED"

# ---- B deletes the comment through the UI; A (open, no reload) drops it.
ab_b eval "$probe_js" --json > "$artifacts/ui-b-05-before-delete.json" 2>&1 || true
delete_path="panel-delete"
if VR_R=ui-b-05-before-delete.json vr truth 'bool((r or {}).get("cards"))' \
  && ab_b click '#pcLayer .pcCard .pcX' > "$artifacts/ui-b-05-delete-click.txt" 2>&1; then
  delete_path="margin-card-x"
else
  ab_b click '#pcReviewBtn' > "$artifacts/ui-b-05-panel-open.txt" 2>&1 || fail "context B: could not open the review panel"
  sleep 0.3
  ab_b click '.pcPanel .pcItemFoot .pcLink:last-child' > "$artifacts/ui-b-05-delete-click.txt" 2>&1 || fail "context B: panel Delete link click failed"
fi
vr setvar delete_path "$delete_path"
poll_ui ab_b ui-b-06-after-delete "$probe_js" 'pill_gone(r)' 4 0.25 || true
vr check ui b_local_delete_hides_pill 'pill_gone(R("ui-b-06-after-delete.json"))' "store.remove -> tray pill hidden, margin card removed"
poll_api ui-srv-04-after-delete GET "$jarA" "$rc_path" 'V("comment_id") in tombs("ui-srv-04-after-delete.json")' 6 0.25 || true
vr check ui server_tombstone_after_b_delete 'V("comment_id") in tombs("ui-srv-04-after-delete.json") and live("ui-srv-04-after-delete.json") == {} and (rev("ui-srv-04-after-delete.json") or 0) > (rev("ui-srv-03-edit.json") or 0)' \
  "store.remove enqueues a delete op; the flush writes a tombstone"
delete_landed="$(date +%s.%N)"
poll_ui ab_a ui-a-07-after-remote-delete "$probe_js" 'pill_gone(r)' 20 0.5 || true
vr check ui a_pill_disappears_without_reload 'pill_gone(R("ui-a-07-after-remote-delete.json"))' \
  "listing poll -> rev bump -> GET -> merge step 1 drops the tombstoned id from A's store"
vr observe ui a_remote_delete_latency_seconds "$(elapsed_since "$delete_landed")"
poll_api ui-srv-05-sessions-after-delete GET "$jarA" /api/sessions \
  'row_rev("ui-srv-05-sessions-after-delete.json") == float(rev("ui-srv-04-after-delete.json") or -1)' 6 1 || true
vr check ui row_rev_tracks_ui_writes 'row_rev("ui-srv-05-sessions-after-delete.json") == float(rev("ui-srv-04-after-delete.json") or -1)' \
  "listing row review_comments_rev carries the browser-driven writes"

# Settle across more than one poll cycle: nobody re-pushes the deleted id.
sleep 7
api GET "$jarA" "$rc_path" ui-srv-06-settled
vr check ui no_resurrection_while_open 'rev("ui-srv-06-settled.json") == rev("ui-srv-04-after-delete.json") and V("comment_id") in tombs("ui-srv-06-settled.json") and live("ui-srv-06-settled.json") == {}' \
  "tombstone guard: merge step 4 never re-pushes an id that has a server tombstone"
ab_a eval "$storage_js" --json > "$artifacts/ui-a-08-storage.json" 2>&1 || true
ab_b eval "$storage_js" --json > "$artifacts/ui-b-08-storage.json" 2>&1 || true
vr observe ui a_storage_after_delete 'R("ui-a-08-storage.json")'
vr observe ui b_storage_after_delete 'R("ui-b-08-storage.json")'

# Reload + re-select in both contexts: still gone, server unchanged.
ui_reload_reselect ab_b b 09
sleep 6
ab_b eval "$probe_js" --json > "$artifacts/ui-b-10-after-reload.json" 2>&1 || true
api GET "$jarA" "$rc_path" ui-srv-07-after-b-reload
vr check ui b_reload_no_resurrection 'pill_gone(R("ui-b-10-after-reload.json")) and rev("ui-srv-07-after-b-reload.json") == rev("ui-srv-04-after-delete.json") and live("ui-srv-07-after-b-reload.json") == {}' \
  "B's localStorage cache and reconcile agree with the server tombstone after reload"
ui_reload_reselect ab_a a 11
sleep 6
ab_a eval "$probe_js" --json > "$artifacts/ui-a-12-after-reload.json" 2>&1 || true
api GET "$jarA" "$rc_path" ui-srv-08-after-a-reload
vr check ui a_reload_no_resurrection 'pill_gone(R("ui-a-12-after-reload.json")) and rev("ui-srv-08-after-a-reload.json") == rev("ui-srv-04-after-delete.json") and live("ui-srv-08-after-a-reload.json") == {}' \
  "A (which held the item before the remote delete) neither shows nor re-pushes it after reload"
ab_a screenshot --full "$artifacts/ui-a-12-after-reload.png" > /dev/null 2>&1 || true

ab_a errors --json > "$artifacts/ui-a-errors.json" 2>&1 || true
ab_b errors --json > "$artifacts/ui-b-errors.json" 2>&1 || true
vr check ui a_no_page_errors 'page_errors("ui-a-errors.json") == []' "no uncaught exception in context A"
vr check ui b_no_page_errors 'page_errors("ui-b-errors.json") == []' "no uncaught exception in context B"

# ==================== PERSISTENCE: server-only restart ====================
api GET "$jarA" "$rc_path" persist-01-before
read_store_file persist-02-store-file
vr check persist store_file_matches_api 'isinstance(store_entry("persist-02-store-file.json"), dict) and int(store_entry("persist-02-store-file.json").get("rev", -1)) == rev("persist-01-before.json") and sorted(i.get("id") for i in store_entry("persist-02-store-file.json").get("items", [])) == sorted(byid("persist-01-before.json"))' \
  "<app_dir>/review_comments.json {version, sessions:{sid:{rev, items}}} is the persisted authority"
restart_server_in_container || fail "in-container server restart failed"
wait_for_pi_session persist-03-sessions-after-restart || fail "session list did not recover after the server restart"
api GET "$jarA" "$rc_path" persist-04-after
vr check persist set_and_rev_unchanged 'S("persist-04-after") == "200" and rev("persist-04-after.json") == rev("persist-01-before.json") and norm("persist-04-after.json") == norm("persist-01-before.json")' \
  "store load() round-trips rev, live items and tombstones exactly"
poll_api persist-05-sessions GET "$jarA" /api/sessions \
  'row_rev("persist-05-sessions.json") == float(rev("persist-01-before.json") or -1)' 6 1 || true
vr check persist row_rev_unchanged 'row_rev("persist-05-sessions.json") == float(rev("persist-01-before.json") or -1)' \
  "listing facts read the reloaded store"

# ==================== SESSION DELETION (last: kills the broker) ====================
printf '%s\n' '{}' > "$root/body-session-delete.json"
api POST "$jarA" "/api/sessions/${session_id}/delete" delete-01-session "$root/body-session-delete.json"
vr check delete session_delete_ok 'S("delete-01-session") == "200" and J("delete-01-session.json").get("ok") is True' "POST /api/sessions/<sid>/delete"
api GET "$jarA" "$rc_path" delete-02-get-after
vr observe delete later_get_status 'S("delete-02-get-after")'
vr observe delete later_get_body 'J("delete-02-get-after.json")'
vr check delete later_get_is_gone 'S("delete-02-get-after") == "404" or (S("delete-02-get-after") == "200" and rev("delete-02-get-after.json") == 0 and items("delete-02-get-after.json") == [])' \
  "route resolves the deleted session as unknown (404) or the store has no entry (rev 0, empty)"
read_store_file delete-03-store-file
vr check delete store_entry_removed 'not J("delete-03-store-file.json").get("_read_error") and store_entry("delete-03-store-file.json") is None' \
  "clear_deleted_session_state drops the session's review_comments entry and saves"
sleep 6
read_store_file delete-04-store-file-settled
vr check delete open_clients_do_not_recreate 'not J("delete-04-store-file-settled.json").get("_read_error") and store_entry("delete-04-store-file-settled.json") is None' \
  "POST for a deleted session 404s (never recreates an entry); clients swallow it"
ab_a errors --json > "$artifacts/delete-05-a-errors.json" 2>&1 || true
ab_b errors --json > "$artifacts/delete-05-b-errors.json" 2>&1 || true
vr check delete no_page_errors_after_delete 'page_errors("delete-05-a-errors.json") == [] and page_errors("delete-05-b-errors.json") == []' \
  "open clients whose selected session was deleted throw nothing (the store swallows its 404; other subsystems must too)"

if vr report; then
  printf 'PASS: review-comment sync verification artifacts=%s report=%s\n' "$artifacts" "$artifacts/report.json"
else
  echo "FAIL: review-comment sync verification failed; report=$artifacts/report.json" >&2
  exit 1
fi
