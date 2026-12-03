#!/usr/bin/env bash
# Real-browser geometry verification for the composer's draft-comment pill.
#
# The review tray pill is a stagedAttachmentChip: on every pointer it must keep
# the composer chrome's 32px visual height and match the staged attachment
# chip's single-line geometry, while its two controls still reach a 44px touch
# target through invisible hit lanes (never through a bigger visual box).
#
# Source modes:
#   (default)      committed HEAD source plus the working tree's app.css overlay
#   --baseline     committed HEAD source only (reproduces the coarse 44px pill)
#   --css <path>   overlay a different app.css
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"

mode="fix"
ref="HEAD"
css="$repo/codoxear/static/app.css"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --baseline) mode="baseline"; shift ;;
    --fix) mode="fix"; shift ;;
    --commit) ref="${2:?--commit needs a ref}"; shift 2 ;;
    --css) css="${2:?--css needs a path}"; shift 2 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

expect="fixed"
[[ "$mode" == "baseline" ]] && expect="baseline"

port="${CODOXEAR_REVIEW_PILL_VERIFY_PORT:-19889}"
[[ "$port" != 8743 ]] || exit 2
image="${CODOXEAR_REVIEW_PILL_VERIFY_IMAGE:-codoxear-sandbox:latest}"
root="$(mktemp -d /tmp/codoxear-review-pill-build.XXXXXX)"
artifacts="$(mktemp -d /tmp/codoxear-review-pill-results.XXXXXX)"
container="codoxear-review-pill-verify-${port}-$$"
session="review-pill-verify-$$"
cleanup() {
  docker logs "$container" > "$artifacts/server.log" 2>&1 || true
  docker cp "$container:/tmp/broker.log" "$artifacts/broker.log" >/dev/null 2>&1 || true
  agent-browser --session "$session" close >/dev/null 2>&1 || true
  agent-browser --session "${session}-coarse" close >/dev/null 2>&1 || true
  [[ -n "${CODOXEAR_REVIEW_PILL_VERIFY_KEEP:-}" ]] || docker rm -f "$container" >/dev/null 2>&1 || true
  /bin/rm -rf "$root"
  echo "artifacts=$artifacts"
}
trap cleanup EXIT

mkdir -p "$root/source"
commit="$(git -C "$repo" rev-parse "${ref}^{commit}")"
git -C "$repo" archive "$commit" | tar -x -C "$root/source"
if [[ "$mode" == "fix" ]]; then
  [[ -f "$css" ]] || { echo "missing stylesheet overlay: $css" >&2; exit 1; }
  cp "$css" "$root/source/codoxear/static/app.css"
  printf '%s\n' "$css" > "$artifacts/css-overlay.txt"
fi
printf '%s\n' "$commit" > "$artifacts/source.txt"
cp "$repo/tests/fixtures/upload_broker.py" "$root/source/tests/fixtures/"

docker run -d --name "$container" -p "127.0.0.1:${port}:19881" \
  -e HOME=/tmp/pill-home -e PYTHONPATH=/workspace -e PYTHONDONTWRITEBYTECODE=1 \
  -e CODEX_WEB_PASSWORD=pill-verify-password -e CODEX_WEB_HOST=0.0.0.0 -e CODEX_WEB_PORT=19881 \
  -e CODEX_WEB_DISCOVER_MIN_INTERVAL_SECONDS=0.1 \
  -v "$root/source:/workspace:ro" -w /workspace "$image" sh -c '
    mkdir -p "$HOME"
    python3 tests/fixtures/upload_broker.py > /tmp/broker.log 2>&1 &
    exec python3 -m codoxear.server
  ' > "$artifacts/container-id.txt"
for _ in $(seq 1 80); do
  code="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/api/me" || true)"
  [[ "$code" == "401" ]] && break
  sleep .25
done
code="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/api/me" || true)"
if [[ "$code" != "401" ]]; then
  echo "server never became ready on port ${port} (last /api/me -> ${code})" >&2
  exit 1
fi
python3 "$repo/scripts/docker_review_pill_geometry_verify.py" --port "$port" --artifacts "$artifacts" \
  --session "$session" --expect "$expect" || {
  agent-browser --session "$session" screenshot "$artifacts/failure.png" >/dev/null 2>&1 || true
  agent-browser --session "${session}-coarse" screenshot "$artifacts/failure-coarse.png" >/dev/null 2>&1 || true
  exit 1
}
