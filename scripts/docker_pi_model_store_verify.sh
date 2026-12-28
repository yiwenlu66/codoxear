#!/usr/bin/env bash
# Usage: scripts/docker_pi_model_store_verify.sh [commit] [fixed|baseline]
# Browser requires agent-browser on PATH and Chrome (CHROME_BIN overrides).
# `baseline` passes only if the old catalog stays stale; `fixed` requires refresh.
# The Git archive supplies all application code; only verifier fixtures come
# from this checkout, so the same test can run against pre-fix commits.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
commit=$(git -C "$repo" rev-parse --verify "${1:-HEAD}^{commit}")
expected=${2:-fixed}
[[ "$expected" == fixed || "$expected" == baseline ]] || exit 2
command -v agent-browser >/dev/null || { echo 'agent-browser is required' >&2; exit 2; }
export CHROME_BIN=${CHROME_BIN:-$(command -v google-chrome)}
root=$(mktemp -d)
artifacts=$(mktemp -d "${CODOXEAR_MODEL_STORE_ARTIFACTS:-/tmp}/codoxear-model-store-${expected}.XXXXXX")
name="codoxear-model-store-${root##*.}"
container=""
cleanup() {
  if [[ -n "$container" ]]; then
    docker logs --tail 150 "$container" > "$artifacts/server.log" 2>&1 || true
    docker rm -f "$container" >/dev/null
  fi
  rm -rf "$root"
}
trap cleanup EXIT
printf 'Artifacts: %s\n' "$artifacts"
printf '%s\n' "$commit" > "$artifacts/commit.txt"
git -C "$repo" archive "$commit" codoxear pyproject.toml README.md LICENSE | tar -x -C "$root"
cat > "$root/Dockerfile" <<'DOCKER'
FROM node:24-slim AS pi
RUN npm install --global @earendil-works/pi-coding-agent@1.5.2

FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends git libatomic1 \
    && rm -rf /var/lib/apt/lists/* && useradd -ms /bin/bash tester
COPY --from=pi /usr/local/bin/node /usr/local/bin/node
COPY --from=pi /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && ln -s ../lib/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js /usr/local/bin/pi
WORKDIR /workspace
COPY pyproject.toml README.md LICENSE ./
COPY codoxear codoxear
RUN npx --yes esbuild codoxear/static/app.js --bundle --minify --format=esm \
      --outfile=codoxear/static/dist/app.bundle.js \
    && python3 -m pip install --no-cache-dir -e .
COPY --chown=tester:tester fixture/ /home/tester/fixture/
COPY --chmod=0755 fixture/pi_model_store_fixture.py /usr/local/bin/pi-instrumented
USER tester
ENV HOME=/home/tester PI_CODING_AGENT_DIR=/home/tester/.pi/agent PI_OFFLINE=1 \
    PI_BIN=/usr/local/bin/pi-instrumented TERM=xterm-256color \
    CODEX_WEB_HOST=0.0.0.0 CODEX_WEB_PORT=8080 \
    CODOXEAR_OAR_INTERCOM=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
CMD ["bash", "-ec", "python3 ~/fixture/pi_model_store_fixture.py init; exec python3 -m codoxear.server"]
DOCKER
mkdir "$root/fixture"
cp "$repo/scripts/fixtures/pi_model_store_fixture.py" "$repo/scripts/fixtures/pi_model_store_provider.ts" "$root/fixture/"
# Stream the archive so Snap Docker does not need the host's /tmp namespace.
image="codoxear-model-store-verify:${commit:0:12}"
tar -C "$root" -cf - . | docker build -t "$image" - > "$artifacts/build.log" 2>&1 || { tail -60 "$artifacts/build.log" >&2; exit 1; }
image_id=$(docker image inspect --format '{{.Id}}' "$image")
printf '%s\n' "$image_id" > "$artifacts/image-id.txt"
# An internal Docker bridge suppresses published ports on current Docker.
# The isolated profile and offline fixture enforce provider behavior; the only
# exposed test surface is this randomly assigned loopback port.
container=$(docker run --init -d -p 127.0.0.1::8080 -e CODEX_WEB_PASSWORD=model-store-fixture "$image_id")
printf '%s\n' "$container" > "$artifacts/container-id.txt"
docker inspect --format '{{.State.Pid}}' "$container" > "$artifacts/container-host-pid.txt"
binding=$(docker port "$container" 8080/tcp)
[[ "$binding" =~ ^127[.]0[.]0[.]1:([0-9]+)$ && "${BASH_REMATCH[1]}" != 8743 ]]
export AGENT_BROWSER_SOCKET_DIR="$root/browser"
mkdir "$AGENT_BROWSER_SOCKET_DIR"
python3 -B "$repo/scripts/fixtures/pi_model_store_browser.py" "$container" "$name" "http://$binding" "$expected" "$artifacts"
