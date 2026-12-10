#!/usr/bin/env bash
# Real-browser discovery gate: two isolated servers, off and exact `default`.
# No brokers/credentials or host runtime mounts are needed for these surfaces.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
commit="$(git -C "$repo" rev-parse --verify "${1:-HEAD}^{commit}")"
short="${commit:0:12}"
port="${CODOXEAR_REST_DISCOVERY_PORT:-19685}"
default_port="$((port + 1))"
[[ "$port" != 8743 && "$default_port" != 8743 ]] || { echo 'refusing live port 8743' >&2; exit 2; }
[[ -z "${CODEXEAR_APP_DIR:-}${CODEX_WEB_APP_DIR:-}" ]] || { echo 'refusing host app-dir override' >&2; exit 2; }
image="${CODOXEAR_REST_DISCOVERY_IMAGE:-codoxear-rest-discovery:$short}"
container="codoxear-rest-discovery-${short}-$$"
root="$(mktemp -d /tmp/codoxear-rest-discovery-build.XXXXXX)"
artifacts="$(mktemp -d /tmp/codoxear-rest-discovery-results.XXXXXX)"
password=docker-rest-password
if docker info >/dev/null 2>&1; then docker=(docker); else docker=(sudo docker); fi
cleanup() {
  "${docker[@]}" logs "$container" > "$artifacts/container.log" 2>&1 || true
  "${docker[@]}" exec "$container" cat /tmp/rest-off.log > "$artifacts/off-server.log" 2>&1 || true
  "${docker[@]}" exec "$container" cat /tmp/rest-default.log > "$artifacts/default-server.log" 2>&1 || true
  "${docker[@]}" rm -f "$container" >/dev/null 2>&1 || true
  /bin/rm -rf "$root"
}
trap cleanup EXIT
playwright="$(python3 - <<'PY'
import shutil
from pathlib import Path
ab = Path(shutil.which('agent-browser')).resolve()
print(next(p / 'node_modules/playwright-core' for p in ab.parents if (p / 'node_modules/playwright-core').is_dir()))
PY
)"
echo "Verifying $short on ports $port/$default_port; artifacts: $artifacts"
git -C "$repo" archive "$commit" | tar -x -C "$root"
# Match deploy.sh: never exercise the tracked bundle from a previous release.
npx --yes esbuild "$root/codoxear/static/app.js" --bundle --minify \
  --outfile="$root/codoxear/static/dist/app.bundle.js" --format=esm > "$artifacts/esbuild.log" 2>&1
"${docker[@]}" build -f "$root/docker/verify.Dockerfile" -t "$image" "$root" > "$artifacts/docker-build.log" 2>&1
"${docker[@]}" run -d --name "$container" \
  -p "127.0.0.1:$port:8080" -p "127.0.0.1:$default_port:8081" \
  -e CODEX_WEB_PASSWORD="$password" -e CODEX_WEB_HOST=0.0.0.0 \
  -e PYTHONDONTWRITEBYTECODE=1 -e PI_OFFLINE=1 \
  "$image" bash -c '
    set -eu
    mkdir -p /tmp/rest-off /tmp/rest-default
    # Keep default outside its lock window regardless of when the gate runs.
    # Both are genuine env-configured servers; no clock/config monkeypatching.
    export TZ="$(python3 -c '\''from datetime import datetime, timezone; print(f"Etc/GMT{datetime.now(timezone.utc).hour - 12:+d}")'\'')"
    env -u CODOXEAR_REST_WINDOW HOME=/tmp/rest-off CODEX_WEB_PORT=8080 \
      python3 -m codoxear.server > /tmp/rest-off.log 2>&1 &
    HOME=/tmp/rest-default CODEX_WEB_PORT=8081 CODOXEAR_REST_WINDOW=default \
      python3 -m codoxear.server > /tmp/rest-default.log 2>&1 &
    wait -n
  ' > "$artifacts/container-id.txt"
for p in "$port" "$default_port"; do
  ready=false
  for _ in $(seq 1 100); do
    if [[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$p/api/me" || true)" == 401 ]]; then ready=true; break; fi
    sleep 0.2
  done
  "$ready" || { echo "server not ready on $p; artifacts: $artifacts" >&2; exit 1; }
done
CODOXEAR_VERIFY_OFF_BASE="http://127.0.0.1:$port" \
CODOXEAR_VERIFY_DEFAULT_BASE="http://127.0.0.1:$default_port" \
CODOXEAR_VERIFY_PASSWORD="$password" CODOXEAR_VERIFY_ARTIFACTS="$artifacts" \
CODOXEAR_VERIFY_PLAYWRIGHT="$playwright" CODOXEAR_VERIFY_COMMIT="$short" \
  node "$root/scripts/docker_rest_discovery_verify.cjs"
echo "Artifacts: $artifacts"
