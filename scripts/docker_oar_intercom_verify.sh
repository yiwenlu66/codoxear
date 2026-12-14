#!/usr/bin/env bash
# Real OAR host + bridge + MCP stdio + installed Pi broker under a fresh Docker HOME.
# Requires sudo Docker, npx and the installed pi-intercom package (no provider credentials).
set -Eeuo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
port="${CODOXEAR_OAR_INTERCOM_VERIFY_PORT:-19695}"
readonly -a docker=(sudo docker)
if [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port == 8743 || port > 65535 )); then
  echo "invalid verifier port or live port 8743: $port" >&2
  exit 2
fi
for var in CODEXEAR_APP_DIR CODEX_WEB_APP_DIR CODOXEAR_APP_DIR; do
  if [[ -v "$var" ]]; then
    echo "refusing host app-dir override: $var" >&2
    exit 2
  fi
done

root="$(mktemp -d /tmp/codoxear-oar-intercom-build.XXXXXX)"
artifacts="$(mktemp -d /tmp/codoxear-oar-intercom-results.XXXXXX)"
container="codoxear-oar-intercom-verify-${root##*.}"
image="codoxear-oar-intercom-verify:working-tree"
container_created=0
cleanup() {
  if (( container_created )); then
    "${docker[@]}" logs "$container" > "$artifacts/container.log" 2>&1 || true
    "${docker[@]}" cp "$container:/tmp/results/." "$artifacts/" || true
    "${docker[@]}" rm -f "$container" >/dev/null || true
  fi
  /bin/rm -rf -- "$root"
}
fail() {
  printf 'FAIL: %s\nartifacts=%s\n' "$*" "$artifacts" >&2
  exit 1
}
trap cleanup EXIT
trap 'fail "line $LINENO (exit $?)"' ERR
printf 'artifacts=%s\n' "$artifacts"

pi_package="${PI_INTERCOM_TEST_PACKAGE:-}"
if [[ -z "$pi_package" ]]; then
  if [[ -f "$HOME/.npm-global/lib/node_modules/pi-intercom/broker/broker.ts" ]]; then
    pi_package="$HOME/.npm-global/lib/node_modules/pi-intercom"
  else
    npm_root="$(npm root -g 2>/dev/null || true)"
    pi_package="${npm_root:+$npm_root/pi-intercom}"
  fi
fi
[[ -n "$pi_package" && -f "$pi_package/broker/broker.ts" ]] || fail "missing installed pi-intercom broker (set PI_INTERCOM_TEST_PACKAGE)"

# Snapshot the current Git working tree (including not-yet-tracked fixtures), without
# local/runtime files or host OAR dependencies. Do not change the source checkout.
context="$root/context"
mkdir -p "$context"
git -C "$repo_root" ls-files -z --cached --others --exclude-standard | python3 -c '
import os, sys
os.chdir(sys.argv[1])
skip = (b".memory/", b"review/", b"codoxear/oar_bridge/node_modules/", b".env/", b"env/")
for path in dict.fromkeys(sys.stdin.buffer.read().split(b"\0")):
    if path and path not in (b".env", b"env") and not path.startswith(skip) and os.path.lexists(path):
        sys.stdout.buffer.write(path + b"\0")
' "$repo_root" > "$root/context-files.nul"
tar --null --no-recursion -C "$repo_root" -T "$root/context-files.nul" -cf - | tar -xf - -C "$context"
npx --yes esbuild "$context/codoxear/static/app.js" --bundle --minify \
  --outfile="$context/codoxear/static/dist/app.bundle.js" --format=esm \
  > "$artifacts/esbuild.log" 2>&1 || fail "esbuild bundle rebuild failed"
cp -a -- "$pi_package/." "$context/pi-intercom-package/"
sha256sum "$pi_package/broker/broker.ts" > "$artifacts/host-broker.sha256"

{
  printf 'FROM node:25-slim AS node_runtime\n'
  cat "$context/docker/sandbox.Dockerfile"
  cat <<'DOCKERFILE'

USER root
COPY --from=node_runtime /usr/local/bin/node /usr/local/bin/node
COPY --from=node_runtime /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -sf ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm
COPY codoxear/oar_bridge/package*.json /workspace/codoxear/oar_bridge/
RUN cd /workspace/codoxear/oar_bridge && npm ci
COPY . /workspace
USER tester
DOCKERFILE
} > "$context/docker/oar-intercom-verify.Dockerfile"
# Include the fresh bundle and all files from the unmodified installed package.
printf '\n!codoxear/static/dist/\n!codoxear/static/dist/app.bundle.js\n!pi-intercom-package/**\n' >> "$context/.dockerignore"
"${docker[@]}" build -f "$context/docker/oar-intercom-verify.Dockerfile" -t "$image" "$context" \
  > "$artifacts/docker-build.log" 2>&1 || fail "Docker image build failed"

# No HOME/socket mounts or even published ports. The HTTP client is in the same
# container and can only reach its own loopback, not a server on the host.
"${docker[@]}" create --init --network none --name "$container" \
  -e HOME=/home/tester -e CODEX_WEB_PASSWORD=oar-intercom-test-password \
  -e CODEX_WEB_HOST=127.0.0.1 -e CODEX_WEB_PORT="$port" \
  -e CODEX_WEB_DISCOVER_MIN_INTERVAL_SECONDS=0.1 \
  -e PI_INTERCOM_TEST_PACKAGE=/workspace/pi-intercom-package -e CODOXEAR_OAR_INTERCOM_NO_SPAWN=1 \
  -e CODOXEAR_OAR_INTERCOM_ASK_TIMEOUT_MS=5000 \
  "$image" bash -Eeuo pipefail -c '
    mkdir -p /tmp/results /tmp/units /tmp/oar-e2e
    sha256sum "$PI_INTERCOM_TEST_PACKAGE/broker/broker.ts" > /tmp/results/container-broker.sha256
    node --version > /tmp/results/node-version.txt
    code=0
    TMPDIR=/tmp/units node --test --test-reporter=tap tests/test_oar_bridge.mjs tests/test_oar_intercom.mjs \
      > /tmp/results/node-tests.tap 2>&1 || code=$?
    tail -n 9 /tmp/results/node-tests.tap
    (( code == 0 )) && grep -Eq "^# pass (69|[7-9][0-9]|[1-9][0-9]{2,})$" /tmp/results/node-tests.tap \
      && grep -Fxq "# fail 0" /tmp/results/node-tests.tap && grep -Fxq "# skipped 0" /tmp/results/node-tests.tap \
      || { echo "FAIL: Node test gate (exit $code)" >&2; exit 1; }

    node --experimental-transform-types "$PI_INTERCOM_TEST_PACKAGE/broker/broker.ts" \
      > /tmp/results/broker.log 2>&1 &
    # /usr/bin/true is only the availability sentinel; the loader replaces the
    # native runtime imports. No agy process, auth state, or model network needed.
    TMPDIR=/tmp/oar-e2e OAR_ANTIGRAVITY_BIN=/usr/bin/true \
      MOCK_OAR_USER_MESSAGE=1 MOCK_OAR_INTERCOM_TRACE=/tmp/results/mock-intercom.jsonl \
      NODE_OPTIONS=--experimental-loader=file:///workspace/tests/mock_oar_loader.mjs \
      python3 -m codoxear.server > /tmp/results/server.log 2>&1 &
    timeout 90s node --experimental-transform-types tests/oar_intercom_http_scenario.mjs \
      2>&1 | tee /tmp/results/scenarios.log
  ' > "$artifacts/container-id.txt" || fail "container create failed"
container_created=1
"${docker[@]}" start -a "$container" || fail "Docker OAR Intercom verification"
printf 'PASS: Docker OAR Intercom verification\nartifacts=%s\n' "$artifacts"
