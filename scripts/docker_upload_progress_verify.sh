#!/usr/bin/env bash
# Docker-isolated behavioral verifier for attachment upload progress and the
# pending-attachment 409 self-heal.
#
# Same isolation contract as scripts/docker_upload_robustness_verify.sh: the app
# is built from a Git archive of the requested commit, runs under a
# container-only HOME, and is driven through the host's agent-browser on a
# loopback port that is never the live 8743. The proxy throttles the upload body
# so the browser's own byte counter is observable, and can hold the catalog so
# the page provably misses a staged attachment (the divergence behind the 409).
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
commit="$(git -C "$repo" rev-parse "${1:-HEAD}^{commit}")"
# Host networking: the browser is on the host, so it must reach the throttling
# proxy's own socket (its small receive buffer is what makes a slow read visible
# to the sender). A published port would add Docker's userland proxy, whose
# buffers absorb the whole body and report 100% instantly.
port="${CODOXEAR_UPLOAD_PROGRESS_PORT:-19895}"
serverPort="${CODOXEAR_UPLOAD_PROGRESS_SERVER_PORT:-19896}"
[[ "$port" != 8743 ]] || exit 2
image="${CODOXEAR_UPLOAD_PROGRESS_IMAGE:-codoxear-iso3:latest}"
root="$(mktemp -d /tmp/codoxear-upprogress-build.XXXXXX)"
artifacts="/tmp/upload-progress-shots"
mkdir -p "$artifacts"
mkdir -p "$artifacts/run"
container="codoxear-upprogress-${port}-$$"
session="upload-progress-$$"
cleanup() {
  docker logs "$container" > "$artifacts/run/server.log" 2>&1 || true
  docker cp "$container:/tmp/proxy.log" "$artifacts/run/proxy.log" >/dev/null 2>&1 || true
  docker cp "$container:/tmp/broker.log" "$artifacts/run/broker.log" >/dev/null 2>&1 || true
  echo "artifacts=$artifacts"
  agent-browser --session "$session" close >/dev/null 2>&1 || true
  docker rm -f "$container" >/dev/null 2>&1 || true
  /bin/rm -rf "$root"
}
trap cleanup EXIT
mkdir -p "$root/source"
git -C "$repo" archive "$commit" | tar -x -C "$root/source"
printf '%s\n' "$commit" > "$artifacts/run/commit.txt"
mkdir -p "$root/source/tests/fixtures"
cp "$repo/tests/fixtures/upload_broker.py" "$repo/tests/fixtures/upload_fault_proxy.py" "$root/source/tests/fixtures/"
docker run -d --name "$container" --network host \
  -e HOME=/tmp/upload-home -e PYTHONPATH=/workspace -e PYTHONDONTWRITEBYTECODE=1 \
  -e CODEX_WEB_PASSWORD=upload-verify-password -e CODEX_WEB_HOST=127.0.0.1 -e CODEX_WEB_PORT="$serverPort" \
  -e CODOXEAR_PROXY_UPSTREAM_PORT="$serverPort" -e CODOXEAR_PROXY_LISTEN_PORT="$port" \
  -e CODEX_WEB_DISCOVER_MIN_INTERVAL_SECONDS=0.1 \
  -v "$root/source:/workspace:ro" -w /workspace "$image" sh -c '
    mkdir -p "$HOME"
    UPLOAD_BROKER_ACCEPT_SEND=1 python3 tests/fixtures/upload_broker.py > /tmp/broker.log 2>&1 &
    UPLOAD_BROKER_ACCEPT_SEND=1 UPLOAD_BROKER_SESSION_ID=second-session python3 tests/fixtures/upload_broker.py > /tmp/broker2.log 2>&1 &
    # A small receive buffer keeps the throttled read visible to the sender:
    # with the default megabytes of kernel buffer the whole body is accepted at
    # once and the browser reports 100% immediately.
    UPLOAD_PROXY_RCVBUF=16384 python3 tests/fixtures/upload_fault_proxy.py > /tmp/proxy.log 2>&1 &
    # Restartable server, so one scenario can replace the attachment envelope
    # and restart exactly as a deploy does (brokers keep running).
    while :; do
      while [ -e /tmp/server.hold ]; do sleep 0.1; done
      python3 -m codoxear.server >> /tmp/server.log 2>&1 &
      echo $! > /tmp/server.pid
      wait $! || true
    done
  ' > "$artifacts/run/container-id.txt"
for _ in $(seq 1 80); do
  [[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/api/me" || true)" == 401 ]] && break
  sleep .25
done
python3 "$repo/scripts/docker_upload_progress_verify.py" \
  --port "$port" --container "$container" --artifacts "$artifacts" --session "$session" || {
  agent-browser --session "$session" screenshot "$artifacts/failure.png" >/dev/null 2>&1 || true
  exit 1
}
echo "artifacts=$artifacts"
