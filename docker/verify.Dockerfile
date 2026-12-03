# Real Pi is installed separately so verification can remain based on the
# pre-existing isolated application image while running a fresh Pi session.
FROM node:25-slim AS pi_runtime

ARG PI_VERSION=0.82.1
RUN npm install --global @earendil-works/pi-coding-agent@${PI_VERSION}

FROM codoxear-iso3:latest

USER root

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libatomic1 \
       libreoffice-writer libreoffice-calc libreoffice-impress \
       ffmpeg \
       fonts-noto-core fonts-noto-cjk \
       poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Test-only fixture tooling: encrypts an OOXML fixture inside the container so
# the Office preview failure path can be exercised against a real encrypted
# document. Never used by the application itself.
RUN python3 -m pip install --no-cache-dir 'msoffcrypto-tool>=5.4' pytest

COPY --from=pi_runtime /usr/local/bin/node /usr/local/bin/node
COPY --from=pi_runtime /usr/local/bin/npm /usr/local/bin/npm
COPY --from=pi_runtime /usr/local/bin/npx /usr/local/bin/npx
COPY --from=pi_runtime /usr/local/lib/node_modules /usr/local/lib/node_modules

# Docker COPY resolves Node's npm/npx symlinks. Recreate them against the
# copied global package tree, including Pi's executable symlink.
RUN ln -sf ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -sf ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && ln -sf ../lib/node_modules/@earendil-works/pi-coding-agent/dist/cli.js /usr/local/bin/pi

COPY . /workspace
RUN chmod -R a+rX /workspace
# Install the copied application into the image's interpreter. The base image
# used to carry this install implicitly; without it the container has no
# `codoxear-broker` entry point and `python3 -m codoxear.server` cannot import
# the package, so every verifier built on this Dockerfile fails at startup.
# Editable, so the install keeps resolving against the COPYed /workspace tree.
RUN python3 -m pip install --no-cache-dir -e /workspace

WORKDIR /workspace
USER tester

ENV HOME=/home/tester \
    PYTHONPATH=/workspace \
    PYTHONDONTWRITEBYTECODE=1

CMD ["python3", "-m", "codoxear.server"]
