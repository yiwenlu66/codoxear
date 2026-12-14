#!/usr/bin/env bash
# Docker-isolated browser verification for as-is attachment upload of a format
# the browser cannot decode (HEIC).
#
# Same isolation boundary as scripts/docker_verify.sh: the app runs from a Git
# archive of the requested commit inside Docker with a throwaway HOME and a fake
# read-only broker, never from the editable checkout and never near the live
# deployment. The browser bundle is rebuilt from that snapshot's sources, so the
# page loads the code under test instead of an earlier release's artifact.
#
# The harness drives the real paperclip path with a real HEIC file and asserts:
#   - the original bytes reach the server unchanged (hash read back inside the
#     container), with no compression phase and no format conversion;
#   - the chip shows no broken thumbnail box for a format Chromium cannot draw;
#   - a HEIC past the upload cap reports the size limit, not a decode error.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
commit="$(git -C "$repo" rev-parse "${1:-HEAD}^{commit}")"
port="${CODOXEAR_HEIC_VERIFY_PORT:-19883}"
[[ "$port" != 8743 ]] || exit 2
image="${CODOXEAR_HEIC_VERIFY_IMAGE:-codoxear-iso3:latest}"
attach_cap=131072
root="$(mktemp -d /tmp/codoxear-heic-build.XXXXXX)"
artifacts="$(mktemp -d /tmp/codoxear-heic-results.XXXXXX)"
container="codoxear-heic-verify-${port}-$$"
session="heic-verify-$$"
cleanup() {
  docker logs "$container" > "$artifacts/server.log" 2>&1 || true
  docker cp "$container:/tmp/broker.log" "$artifacts/broker.log" >/dev/null 2>&1 || true
  echo "artifacts=$artifacts"
  agent-browser --session "$session" close >/dev/null 2>&1 || true
  docker rm -f "$container" >/dev/null 2>&1 || true
  /bin/rm -rf "$root"
}
trap cleanup EXIT
mkdir -p "$root/source"
git -C "$repo" archive "$commit" | tar -x -C "$root/source"
printf '%s\n' "$commit" > "$artifacts/commit.txt"
mkdir -p "$root/source/tests/fixtures"
cp "$repo/tests/fixtures/upload_broker.py" "$root/source/tests/fixtures/"
# The browser loads the tracked bundle, so rebuild it from this snapshot's
# sources: a verifier that only archives a commit executes the previous
# release's frontend.
if ! (cd "$root/source" && npx --yes esbuild codoxear/static/app.js --bundle --format=esm \
      --outfile=codoxear/static/dist/app.bundle.js --log-level=warning) \
      > "$artifacts/bundle-build.log" 2>&1; then
  echo "bundle rebuild failed; see $artifacts/bundle-build.log" >&2
  exit 1
fi
docker run -d --name "$container" -p "127.0.0.1:${port}:19881" \
  -e HOME=/tmp/heic-home -e PYTHONPATH=/workspace -e PYTHONDONTWRITEBYTECODE=1 \
  -e CODEX_WEB_PASSWORD=heic-verify-password -e CODEX_WEB_HOST=127.0.0.1 -e CODEX_WEB_PORT=19881 \
  -e CODEX_WEB_DISCOVER_MIN_INTERVAL_SECONDS=0.1 \
  -e CODEX_WEB_ATTACH_MAX_BYTES="$attach_cap" \
  -v "$root/source:/workspace:ro" -w /workspace "$image" sh -c '
    mkdir -p "$HOME"
    python3 tests/fixtures/upload_broker.py > /tmp/broker.log 2>&1 &
    exec python3 -m codoxear.server
  ' > "$artifacts/container-id.txt"
for _ in $(seq 1 80); do
  [[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/api/me" || true)" == 401 ]] && break
  sleep .25
done
python3 "$repo/scripts/docker_heic_upload_verify.py" --port "$port" --container "$container" \
  --artifacts "$artifacts" --session "$session" --fixture "$repo/tests/fixtures/heic/photo.HEIC" \
  --attach-cap "$attach_cap" || {
  agent-browser --session "$session" screenshot "$artifacts/failure.png" >/dev/null 2>&1 || true
  exit 1
}
echo "artifacts=$artifacts"
