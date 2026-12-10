#!/usr/bin/env bash
# Docker-isolated end-to-end behavioral verification for Codoxear rest mode.
#
# Runs a real codoxear.server, a real codoxear-broker wrapping real Pi against
# a local streaming OpenAI-compatible provider inside Docker, and drives real
# Chromium (desktop 1280x800 + coarse-pointer phone 390x844) through the full
# rest-mode lifecycle:
#   1. Dynamic CODOXEAR_REST_WINDOW computed at container start (+2m..+5m)
#   2. Pre-window urgent wind-down banner, SW transcript caching, turn crossing boundary
#   3. Automatic lock at window start without reload, 423 gate, empty digest, agent untouched
#   4. Offline reload during rest window (offline rest screen, zero cache leak)
#   5. Back online: countdown, short-reason rejection, unlock banner, one-tap rearm, reload durability
#   6. Automatic reopen after window end, morning digest (session + ledger), select, dismiss persistence
#   7. Desktop + 390x844 phone screenshots saved to /tmp/rest-e2e (or CODOXEAR_REST_SCREENSHOTS)
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/docker_rest_mode_verify.sh [commit]

Environment:
  CODOXEAR_REST_PORT         Loopback port (default: 19683; never 8743)
  CODOXEAR_REST_IMAGE        Docker image tag (default: codoxear-rest-verify:<commit>)
  CODOXEAR_REST_PASSWORD     Login password (default: docker-rest-password)
  CODOXEAR_REST_SCREENSHOTS  Screenshot output dir (default: /tmp/rest-e2e)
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
port="${CODOXEAR_REST_PORT:-19683}"
provider_port=19684
password="${CODOXEAR_REST_PASSWORD:-docker-rest-password}"
image="${CODOXEAR_REST_IMAGE:-codoxear-rest-verify:${short_commit}}"
container="codoxear-rest-verify-${short_commit}-${port}-$$"
root="$(mktemp -d /tmp/codoxear-rest-build.XXXXXX)"
artifacts="$(mktemp -d /tmp/codoxear-rest-results.XXXXXX)"
screenshots="${CODOXEAR_REST_SCREENSHOTS:-/tmp/rest-e2e}"
home_dir="$root/home"
readonly root artifacts screenshots home_dir

if [[ "$port" == "8743" ]]; then
  echo "refusing live Codoxear port 8743" >&2
  exit 2
fi
if [[ -n "${CODEXEAR_APP_DIR:-}${CODEX_WEB_APP_DIR:-}" ]]; then
  echo "refusing host app-dir override; unset CODEXEAR_APP_DIR and CODEX_WEB_APP_DIR" >&2
  exit 2
fi
for bin in git tar docker node npx agent-browser python3; do
  command -v "$bin" >/dev/null || { echo "required tool missing: $bin" >&2; exit 2; }
done

playwright_path="$(python3 - <<'PY'
import shutil
from pathlib import Path
ab = Path(shutil.which("agent-browser")).resolve()
pw = next((p / "node_modules" / "playwright-core" for p in ab.parents if (p / "node_modules" / "playwright-core").is_dir()), None)
print(pw or "")
PY
)"
[[ -n "$playwright_path" ]] || { echo "playwright-core not found next to agent-browser" >&2; exit 2; }

if docker info >/dev/null 2>&1; then
  readonly -a docker=(docker)
else
  readonly -a docker=(sudo docker)
fi

mkdir -p "$screenshots" "$home_dir/.pi/agent" "$home_dir/proj" "$home_dir/.local/share"
/bin/rm -f "$screenshots"/*.png

cleanup() {
  "${docker[@]}" logs "$container" > "$artifacts/container.log" 2>&1 || true
  "${docker[@]}" exec "$container" sh -lc 'cat "$HOME/local_provider.log" 2>/dev/null || true' > "$artifacts/local_provider.log" 2>&1 || true
  "${docker[@]}" exec "$container" sh -lc 'cat "$HOME/broker.log" 2>/dev/null || true' > "$artifacts/broker.log" 2>&1 || true
  "${docker[@]}" exec "$container" sh -lc 'cat "$HOME/.local/share/codoxear/rest_mode.json" 2>/dev/null || true' > "$artifacts/rest_mode.json" 2>&1 || true
  "${docker[@]}" rm -f "$container" >/dev/null 2>&1 || true
  /bin/rm -rf "$root" >/dev/null 2>&1 || sudo /bin/rm -rf "$root" >/dev/null 2>&1 || true
}
trap cleanup EXIT

fail() {
  echo "FAIL: $*" >&2
  echo "artifacts: $artifacts" >&2
  exit 1
}

cat > "$home_dir/.pi/agent/models.json" <<JSON
{
  "providers": {
    "local": {
      "baseUrl": "http://127.0.0.1:${provider_port}/v1",
      "apiKey": "local-test-key",
      "api": "openai-completions",
      "models": [
        {
          "id": "local-1",
          "reasoning": false,
          "contextWindow": 100000,
          "maxTokens": 4096,
          "input": ["text"]
        }
      ]
    }
  }
}
JSON

cat > "$home_dir/.pi/agent/settings.json" <<'JSON'
{
  "defaultProvider": "local",
  "defaultModel": "local-1",
  "retry": { "enabled": false },
  "quietStartup": true
}
JSON

cat > "$home_dir/local_provider.py" <<'PY'
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
START_TS = float(sys.argv[2])
LOG_PATH = sys.argv[3]


def note(event, **extra):
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": time.time(), "event": event, **extra}) + "\n")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = b'{"ok":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        text = raw.decode("utf-8", errors="replace")
        is_cross = "CROSS_BOUNDARY" in text
        note("request", path=self.path, bytes=len(raw), cross=is_cross)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def chunk(delta, finish=None, usage=None, choices=True):
            obj = {
                "id": "chatcmpl-rest-e2e",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": "local-1",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if choices else [],
            }
            if usage:
                obj["usage"] = usage
            self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode("utf-8"))
            self.wfile.flush()

        chunk({"role": "assistant", "content": ""})
        if is_cross:
            chunk({"content": "Working across the rest boundary... "})
            note("cross_started")
            target = START_TS + 12.0
            while time.time() < target:
                time.sleep(0.5)
            chunk({"content": "OVERNIGHT_TURN_DONE_8821"})
            note("cross_finished")
        else:
            time.sleep(0.2)
            chunk({"content": "CANARY_SECRET_TRANSCRIPT_TEXT_7741"})
            note("warmup_finished")

        chunk({}, finish="stop")
        chunk({}, usage={"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}, choices=False)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


note("provider_up", port=PORT, start_ts=START_TS)
ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
PY

cat > "$home_dir/compute_window.py" <<'PY'
import json
import time
from datetime import datetime, timedelta

now = datetime.now()
floor_min = now.replace(second=0, microsecond=0)
lead_min = 3 if now.second >= 40 else 2
start_dt = floor_min + timedelta(minutes=lead_min)
end_dt = start_dt + timedelta(minutes=3)
window_str = f"{start_dt.strftime('%H:%M')}-{end_dt.strftime('%H:%M')}"
payload = {
    "window": window_str,
    "start_ts": int(time.mktime(start_dt.timetuple())),
    "end_ts": int(time.mktime(end_dt.timetuple())),
    "computed_at": time.time(),
}
with open("/home/tester/window.json", "w", encoding="utf-8") as fh:
    json.dump(payload, fh)
print("computed rest window:", payload, flush=True)
PY

chmod -R a+rwX "$home_dir"

# Build the exact committed application and rebuild the browser bundle with the
# same esbuild command scripts/deploy.sh uses.
ctx="$root/ctx"
mkdir -p "$ctx/docker"
git -C "$repo_root" archive --format=tar "$target_commit" | tar -x -C "$ctx"
install -m 644 "$repo_root/docker/verify.Dockerfile" "$ctx/docker/verify.Dockerfile"

npx --yes esbuild "$ctx/codoxear/static/app.js" --bundle --minify \
  --outfile="$ctx/codoxear/static/dist/app.bundle.js" --format=esm \
  > "$artifacts/esbuild.log" 2>&1 || fail "esbuild bundle rebuild failed; see $artifacts/esbuild.log"

"${docker[@]}" build --file "$ctx/docker/verify.Dockerfile" --tag "$image" "$ctx" \
  > "$artifacts/docker-build.log" 2>&1 || fail "docker build failed; see $artifacts/docker-build.log"

echo "Starting container $container on 127.0.0.1:${port} (commit ${short_commit})..."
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
  --mount "type=bind,src=$home_dir,dst=/home/tester" \
  --workdir /workspace \
  "$image" \
  bash -c '
    set -eu
    cd /workspace
    python3 /home/tester/compute_window.py
    start_ts="$(python3 -c '\''import json; print(json.load(open("/home/tester/window.json"))["start_ts"])'\'')"
    rest_window="$(python3 -c '\''import json; print(json.load(open("/home/tester/window.json"))["window"])'\'')"

    python3 /home/tester/local_provider.py 19684 "$start_ts" /home/tester/local_provider.log \
      >"$HOME/local_provider.out" 2>&1 &
    for _ in $(seq 1 40); do
      if python3 -c '\''import urllib.request; urllib.request.urlopen("http://127.0.0.1:19684/v1/health", timeout=1)'\'' >/dev/null 2>&1; then
        break
      fi
      sleep 0.25
    done

    CODEX_WEB_AGENT_BACKEND=pi CODEX_WEB_OWNER=web PI_BIN=pi PI_OFFLINE=1 \
      codoxear-broker --cwd /home/tester/proj -- \
        --no-extensions --no-skills --no-prompt-templates --no-context-files \
        --provider local --model local-1 >"$HOME/broker.log" 2>&1 &

    for _ in $(seq 1 120); do
      meta="$(find "$HOME/.local/share/codoxear/socks" -maxdepth 1 -type f -name "*.json" -print -quit 2>/dev/null || true)"
      if test -n "$meta" && grep -Eq "\"session_id\"[[:space:]]*:[[:space:]]*\"[^\"]+\"" "$meta"; then
        break
      fi
      sleep 0.5
    done

    export CODOXEAR_REST_WINDOW="$rest_window"
    export CODOXEAR_REST_WARN_MINUTES=30
    export CODOXEAR_REST_UNLOCK_DELAY_SECONDS=10
    exec python3 -m codoxear.server
  ' > "$artifacts/container-id.txt" || fail "container start failed"

for _ in $(seq 1 120); do
  code="$(curl -sS -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/api/me" 2>/dev/null || true)"
  if [[ "$code" == "401" ]]; then
    break
  fi
  if [[ "$("${docker[@]}" inspect -f '{{.State.Running}}' "$container" 2>/dev/null || true)" != "true" ]]; then
    fail "container exited before server became ready"
  fi
  sleep 0.5
done
[[ "${code:-}" == "401" ]] || fail "server did not reach 401 readiness"

CODOXEAR_VERIFY_BASE="http://127.0.0.1:${port}" \
CODOXEAR_VERIFY_PASSWORD="$password" \
CODOXEAR_VERIFY_CONTAINER="$container" \
CODOXEAR_VERIFY_DOCKER="${docker[*]}" \
CODOXEAR_VERIFY_ARTIFACTS="$artifacts" \
CODOXEAR_VERIFY_SCREENSHOTS="$screenshots" \
CODOXEAR_VERIFY_PLAYWRIGHT="$playwright_path" \
CODOXEAR_VERIFY_WINDOW_JSON="$home_dir/window.json" \
CODOXEAR_VERIFY_COMMIT="$short_commit" \
  node "$repo_root/scripts/docker_rest_mode_verify.cjs"
