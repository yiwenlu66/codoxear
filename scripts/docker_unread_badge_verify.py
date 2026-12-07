#!/usr/bin/env python3
"""Rebuild a staged source snapshot and run unread badge acceptance in Docker.

    python3 scripts/docker_unread_badge_verify.py --working-tree
    python3 scripts/docker_unread_badge_verify.py --commit HEAD

Requires the installed codoxear-sandbox:latest image, npm/esbuild, and the
Chromium/Playwright shipped with agent-browser. No application runs on the host.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = "tests/fixtures/unread_badge_broker.py"
IMAGE = "codoxear-sandbox:latest"
PORT = 19698  # container port only; Docker chooses the loopback host port
PASSWORD = "unread-fixture-password"


def run(*args, check=True, timeout=60, **kwargs):
    return subprocess.run(args, check=check, timeout=timeout, **kwargs)


def capture(*args, check=True, timeout=60):
    result = run(*args, check=False, timeout=timeout, capture_output=True, text=True)
    if check and result.returncode:
        raise RuntimeError(f"{args!r}: {result.stderr.strip()} ({result.returncode})")
    return result


def copy_stage(stage: Path, opt: argparse.Namespace) -> str:
    commit = capture("git", "-C", ROOT, "rev-parse", "--verify", f"{opt.commit or 'HEAD'}^{{commit}}").stdout.strip()
    if opt.working_tree:
        # Include feature modules not yet tracked, but never stage project root,
        # .env, memory, tests, logs, or any developer runtime/profile directories.
        paths = run("git", "-C", ROOT, "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                    "--", "codoxear/", check=True, stdout=subprocess.PIPE).stdout
        for name in sorted(set(os.fsdecode(paths).split("\0")) - {""}):
            src = ROOT / name
            if not src.exists() and not src.is_symlink():  # tracked deletion
                continue
            if not src.is_file() or src.resolve() != src or not src.is_relative_to(ROOT / "codoxear"):
                raise RuntimeError(f"not a regular allowlisted source file: {name}")
            dst = stage / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    else:
        archive = stage.parent / "commit.tar"
        run("git", "-C", ROOT, "archive", "--format=tar", f"--output={archive}", commit, "codoxear/")
        run("tar", "-xf", archive, "-C", stage)
        if any(p.is_symlink() for p in stage.rglob("*")):
            raise RuntimeError("symlinks are not supported in the source snapshot")
        archive.unlink()
    # Version the app under test separately from the driver and its fixture.
    shutil.copyfile(ROOT / FIXTURE, stage / "unread_badge_broker.py")
    return commit


def provenance(stage: Path, bundle: Path, commit: str, working_tree: bool) -> dict:
    digest = hashlib.sha256()
    for file in sorted(p for p in stage.rglob("*") if p.is_file()):
        if file == bundle:
            continue
        digest.update(file.relative_to(stage).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return {"mode": "working-tree" if working_tree else "commit", "base_commit": commit,
            "staged_sources_sha256": digest.hexdigest(), "rebuilt_bundle_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
            "driver_sha256": hashlib.sha256(Path(__file__).with_suffix(".cjs").read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--working-tree", action="store_true", help="stage current allowlisted sources")
    mode.add_argument("--commit", metavar="REF", help="stage app source from an exact Git ref")
    opt = parser.parse_args()
    if os.environ.get("CODEXEAR_APP_DIR") or os.environ.get("CODEX_WEB_APP_DIR"):
        parser.error("refusing host app directory overrides")
    for binary in ("git", "tar", "docker", "node", "npx", "agent-browser"):
        if not shutil.which(binary):
            parser.error(f"missing {binary}")
    agent = Path(shutil.which("agent-browser")).resolve()
    playwright = next((parent / "node_modules/playwright-core" for parent in agent.parents
                       if (parent / "node_modules/playwright-core").is_dir()), None)
    if playwright is None:
        parser.error("could not locate playwright-core next to agent-browser")

    artifacts = Path(tempfile.mkdtemp(prefix="codoxear-unread-badge-results."))
    print(f"artifacts={artifacts}", flush=True)
    container_id = None
    try:
        capture("docker", "image", "inspect", IMAGE)  # use local image; no pull/build
        with tempfile.TemporaryDirectory(prefix="codoxear-unread-badge-stage.") as tmp:
            stage = Path(tmp) / "workspace"
            stage.mkdir(mode=0o755)
            commit = copy_stage(stage, opt)
            bundle = stage / "codoxear/static/dist/app.bundle.js"
            bundle.parent.mkdir(parents=True, exist_ok=True)
            bundle.unlink(missing_ok=True)
            with (artifacts / "esbuild.log").open("w") as log:
                run("npx", "--offline", "--yes", "esbuild", "codoxear/static/app.js", "--bundle", "--minify",
                    "--outfile=codoxear/static/dist/app.bundle.js", "--format=esm", cwd=stage,
                    stdout=log, stderr=subprocess.STDOUT)
            run("node", "--input-type=module", "--check", stdin=bundle.open("rb"))
            source = provenance(stage, bundle, commit, opt.working_tree)
            (artifacts / "source.json").write_text(json.dumps(source, indent=2) + "\n")

            # Docker owns the host port allocation; never connect to a port
            # supplied by the user or a reused, already-running host service.
            name = f"codoxear-unread-badge-{uuid.uuid4().hex[:12]}"
            container_id = capture(
                "docker", "create", "--pull=never", "--name", name, "-p", f"127.0.0.1::{PORT}",
                "--mount", f"type=bind,src={stage},dst=/workspace,readonly",
                "-e", "HOME=/home/tester", "-e", "PYTHONPATH=/workspace", "-e", "PYTHONDONTWRITEBYTECODE=1",
                "-e", "CODOXEAR_UNREAD_FIXTURE=1", "-e", "CODEX_WEB_HOST=0.0.0.0", "-e", f"CODEX_WEB_PORT={PORT}",
                "-e", "CODEX_WEB_DISCOVER_MIN_INTERVAL_SECONDS=0.1", "-e", f"CODEX_WEB_PASSWORD={PASSWORD}",
                IMAGE, "python3", "/workspace/unread_badge_broker.py",
            ).stdout.strip()
            (artifacts / "container-id.txt").write_text(container_id + "\n")
            capture("docker", "start", container_id)
            addr = capture("docker", "port", container_id, f"{PORT}/tcp").stdout.strip()
            ip, sep, port = addr.partition(":")
            if not sep or ip != "127.0.0.1" or not port.isdecimal() or int(port) == 8743:
                raise RuntimeError(f"refusing non-sandbox port mapping: {addr!r}")
            # Readiness is signalled by the fixture only after a successful
            # in-container 401 check; nothing probes an unverified host port.
            until = time.monotonic() + 25
            while True:
                ping = run("docker", "exec", "-i", container_id, "python3", "/workspace/unread_badge_broker.py",
                           "control", input='{"op":"ping"}', capture_output=True, text=True, check=False, timeout=3)
                if ping.returncode == 0:
                    break
                if time.monotonic() >= until:
                    raise RuntimeError(f"sandbox fixture did not start: {ping.stderr.strip()}")
                time.sleep(.15)
            (artifacts / "boot.json").write_text(ping.stdout)

            env = dict(os.environ, UNREAD_BADGE_BASE=f"http://{addr}", UNREAD_BADGE_CONTAINER=container_id,
                       UNREAD_BADGE_PASSWORD=PASSWORD, UNREAD_BADGE_ARTIFACTS=str(artifacts),
                       UNREAD_BADGE_PLAYWRIGHT=str(playwright))
            with (artifacts / "driver.log").open("w") as log:
                result = run("node", Path(__file__).with_suffix(".cjs"), env=env, check=False, timeout=240,
                             stdout=log, stderr=subprocess.STDOUT)
            print((artifacts / "driver.log").read_text(), end="", flush=True)
            if result.returncode:
                raise SystemExit(f"browser verification failed (status {result.returncode}; see {artifacts})")
    finally:
        if container_id:
            try:
                logs = capture("docker", "logs", container_id, check=False)
                (artifacts / "server.log").write_text(logs.stdout + logs.stderr)
            finally:
                removal = capture("docker", "rm", "-f", container_id, check=False)
                (artifacts / "cleanup.txt").write_text(f"exit={removal.returncode}\n{removal.stdout}{removal.stderr}")
                if removal.returncode:
                    raise RuntimeError(f"sandbox cleanup failed: {removal.stderr}")
        print(f"artifacts={artifacts}", flush=True)


if __name__ == "__main__":
    main()
