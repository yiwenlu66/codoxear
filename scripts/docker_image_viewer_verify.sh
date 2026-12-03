#!/usr/bin/env bash
# Docker-only behavioral acceptance for the transcript image viewer.
#
# Serves a real transcript with three images from a clean `git archive HEAD`
# snapshot inside Docker, then drives a real Chromium against it: a desktop
# (fine-pointer) pass with real mouse/keyboard/ctrl+wheel input, and a phone
# (touch, coarse-pointer) pass with real CDP touch points — two-finger pinch,
# double tap, swipe, drag-down dismiss. Never touches the live deployment.
#
# Artifacts (report.json, screenshots, server log): /tmp/codoxear-image-viewer-results.*
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
exec python3 "$repo/scripts/docker_image_viewer_verify.py" "$@"
