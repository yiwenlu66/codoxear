#!/usr/bin/env python3
"""Docker-only image viewer acceptance against the committed source.

Builds a clean `git archive HEAD` snapshot, serves it from the sandbox image
with a read-only fixture broker (two sessions; the first one's transcript holds
three local images, including a 120px one, plus a linked image), and hands a
real Chromium to `docker_image_viewer_verify.cjs`, which performs the gestures
and asserts the outcomes. This file owns isolation and teardown only.

Artifacts land in /tmp/codoxear-image-viewer-results.*
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

if not __debug__:
    raise SystemExit("Refusing optimized Python: verification requires enabled assertions")
ROOT = Path(__file__).resolve().parents[1]
try:
    PORT = int(os.environ.get("CODOXEAR_IMAGE_VIEWER_PORT", "19697"))
except ValueError:
    raise SystemExit("CODOXEAR_IMAGE_VIEWER_PORT must be an integer") from None
if not 1 <= PORT <= 65535 or PORT == 8743:
    raise SystemExit("Refusing invalid/live port (8743)")
if os.environ.get("CODEXEAR_APP_DIR") or os.environ.get("CODEX_WEB_APP_DIR"):
    raise SystemExit("Refusing host app-dir override")
missing = [name for name in ("git", "tar", "docker", "node", "agent-browser") if not shutil.which(name)]
if missing:
    raise SystemExit("Missing required binaries: " + ", ".join(missing))
try:
    from PIL import Image, ImageDraw
except ImportError:
    raise SystemExit("Missing Pillow (python3 -m pip install pillow)") from None

ARTIFACTS = Path(tempfile.mkdtemp(prefix="codoxear-image-viewer-results."))
TEMP = Path(tempfile.mkdtemp(prefix="codoxear-image-viewer-build."))
CONTAINER = f"codoxear-image-viewer-{os.getpid()}"
IMAGE = os.environ.get("CODOXEAR_IMAGE_VIEWER_IMAGE", "codoxear-sandbox:latest")
BASE = f"http://127.0.0.1:{PORT}"
PASSWORD = "image-viewer-password"

MARKDOWN = """Here are the visual checks from the latest run.

![Interface capture](./shots/app-screenshot.png)

The latency chart shows the two response-time series.

![Latency plot](./latency.png)

A small mark verifies that Fit does not enlarge images.

![Small mark](./mark.png)

A linked image keeps its link: [![Linked mark](./mark.png)](https://example.com/linked)
"""

FIXTURE = r'''
import json, os, socket, threading
from pathlib import Path
home = Path.home()
socks = home / '.local/share/codoxear/socks'
socks.mkdir(parents=True, exist_ok=True)
text = json.loads(Path('/proof/markdown.json').read_text())

def rows(thread, body):
    return [
     {'type':'session','version':3,'id':thread,'cwd':'/proof','timestamp':'2026-11-29T10:00:00Z'},
     {'type':'message','id':'u1','timestamp':'2026-11-29T10:00:00Z','message':{'role':'user','content':[{'type':'text','text':'Can you inspect these captures and the latency plot?'}]}},
     {'type':'message','id':'a1','parentId':'u1','timestamp':'2026-11-29T10:00:01Z','message':{'role':'assistant','model':'fixture-model','stopReason':'stop','content':[{'type':'text','text':body}]}},
    ]

def serve(name, start_ts, body):
    log = home / f'{name}.jsonl'
    log.write_text(''.join(json.dumps(row)+'\n' for row in rows(f'{name}-thread', body)))
    sock = socks / f'{name}.sock'
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock)); server.listen(16)
    sock.with_suffix('.json').write_text(json.dumps({'session_id':name,'agent_backend':'pi','owner':'web','broker_pid':os.getpid(),'codex_pid':os.getpid(),'cwd':'/proof','start_ts':start_ts,'log_path':str(log),'control_protocol_version':2,'control_capabilities':{'sync_send':True,'key_write_errors':True}}))
    while True:
        conn, _ = server.accept()
        with conn:
            data = b''
            while not data.endswith(b'\n'):
                chunk = conn.recv(65536)
                if not chunk: break
                data += chunk
            try:
                request = json.loads(data)
            except ValueError:
                continue
            with (home / 'control.jsonl').open('a') as out: out.write(json.dumps(request)+'\n')
            response = {'busy':False,'turn_open':False,'queue_len':0,'interrupted_idle':False,'token':None} if request.get('cmd') == 'state' else {'error':'read-only fixture'}
            conn.sendall(json.dumps(response).encode()+b'\n')

threading.Thread(target=serve, args=('other', 1792749500.0, 'A second session without images.'), daemon=True).start()
serve('images', 1792749600.0, text)
'''


def run(args, *, check=True, timeout=120, env=None):
    return subprocess.run([str(a) for a in args], check=check, capture_output=True, text=True, timeout=timeout, env=env)


def docker(*args, check=True, timeout=120):
    return run(["docker", *args], check=check, timeout=timeout)


def write_assets(root: Path) -> None:
    """Three images with known pixel sizes; content makes zoom levels legible."""
    (root / "shots").mkdir()
    capture = Image.new("RGB", (1800, 1200), "#f3efe6")
    draw = ImageDraw.Draw(capture)
    draw.rectangle((0, 0, 1799, 71), fill="#2f2b26")
    draw.rectangle((0, 72, 359, 1199), fill="#e4ddd0")
    for row in range(14):
        top = 110 + row * 76
        draw.rectangle((24, top, 335, top + 52), outline="#8d8278", width=2)
        draw.rectangle((400, top, 400 + 300 + (row * 97) % 900, top + 52), fill="#ffffff", outline="#cfc6b8", width=2)
    # A one-pixel checkerboard: only crisp when pixels are not smoothed.
    for y in range(600, 664):
        for x in range(1500, 1564):
            capture.putpixel((x, y), (20, 20, 20) if (x + y) % 2 else (245, 245, 245))
    draw.rectangle((0, 0, 1799, 1199), outline="#cb704c", width=6)
    capture.save(root / "shots" / "app-screenshot.png")

    plot = Image.new("RGB", (1100, 620), "#fcfbf7")
    draw = ImageDraw.Draw(plot)
    for i in range(5):
        y = 110 + i * 100
        draw.line((80, y, 1040, y), fill="#e8e2d8", width=2)
    for color, amplitude, base in (("#cb704c", 60, 250), ("#776eaa", 45, 400)):
        points = [(80 + i * 10, base - amplitude * math.sin(i / 10) - 20 * math.sin(i / 3)) for i in range(97)]
        draw.line(points, fill=color, width=5)
    draw.rectangle((0, 0, 1099, 619), outline="#342b25", width=4)
    plot.save(root / "latency.png")

    mark = Image.new("RGB", (120, 120), "#d97c59")
    draw = ImageDraw.Draw(mark)
    draw.ellipse((24, 24, 96, 96), fill="#fff8ef")
    draw.rectangle((52, 37, 68, 83), fill="#d97c59")
    mark.save(root / "mark.png")


def main() -> None:
    print(f"artifacts={ARTIFACTS}", flush=True)
    TEMP.chmod(0o755)
    write_assets(TEMP)
    (TEMP / "fixture.py").write_text(FIXTURE)
    (TEMP / "markdown.json").write_text(json.dumps(MARKDOWN))
    snapshot = TEMP / "snapshot"
    snapshot.mkdir()
    archive = TEMP / "head.tar"
    commit = run(["git", "-C", ROOT, "rev-parse", "HEAD"]).stdout.strip()
    run(["git", "-C", ROOT, "archive", "--format=tar", f"--output={archive}", "HEAD"])
    run(["tar", "-xf", archive, "-C", snapshot])
    archive.unlink()
    # The browser loads the tracked dist/app.bundle.js, which is an earlier
    # release's artifact: a verifier that only archives the commit executes the
    # previous release's frontend, so an edited viewer can be present and green
    # while the browser still runs the old behavior. Rebuild it from this
    # snapshot exactly the way deploy.sh does.
    run([
        "npx", "--yes", "esbuild", snapshot / "codoxear" / "static" / "app.js",
        "--bundle", "--minify", "--format=esm",
        f"--outfile={snapshot / 'codoxear' / 'static' / 'dist' / 'app.bundle.js'}",
    ])
    (ARTIFACTS / "source.txt").write_text(commit + "\n")
    if docker("image", "inspect", IMAGE, check=False).returncode != 0:
        build = docker("build", "-f", snapshot / "docker/sandbox.Dockerfile", "-t", IMAGE, snapshot, timeout=1800)
        (ARTIFACTS / "docker-build.log").write_text(build.stdout + build.stderr)
    docker("run", "-d", "--name", CONTAINER, "-p", f"127.0.0.1:{PORT}:{PORT}",
           "-e", "HOME=/home/tester", "-e", f"CODEX_WEB_PASSWORD={PASSWORD}",
           "-e", "CODEX_WEB_HOST=0.0.0.0", "-e", f"CODEX_WEB_PORT={PORT}",
           "-e", "PYTHONPATH=/workspace", "-e", "PYTHONDONTWRITEBYTECODE=1",
           "--mount", f"type=bind,src={snapshot},dst=/workspace,readonly",
           "--mount", f"type=bind,src={TEMP},dst=/proof,readonly", IMAGE,
           "bash", "-c", "mkdir -p \"$HOME\"; python3 /proof/fixture.py >/tmp/fixture.log 2>&1 & exec python3 -m codoxear.server")
    for _ in range(160):
        try:
            urllib.request.urlopen(BASE + "/api/me", timeout=1)
        except urllib.error.HTTPError as err:
            if err.code == 401:
                break
        except (OSError, TimeoutError):
            pass
        time.sleep(.25)
    else:
        raise AssertionError("Docker server did not become ready")

    # The driver uses the Playwright that ships with agent-browser (same
    # Chromium), because the phone pass needs raw CDP touch points.
    agent_browser = Path(shutil.which("agent-browser")).resolve()
    playwright = next((parent / "node_modules" / "playwright-core" for parent in agent_browser.parents
                       if (parent / "node_modules" / "playwright-core").is_dir()), None)
    assert playwright, "playwright-core not found next to agent-browser"
    env = dict(os.environ, CODOXEAR_VERIFY_BASE=BASE, CODOXEAR_VERIFY_PASSWORD=PASSWORD,
               CODOXEAR_VERIFY_ARTIFACTS=str(ARTIFACTS), CODOXEAR_VERIFY_PLAYWRIGHT=str(playwright))
    driver = run(["node", ROOT / "scripts" / "docker_image_viewer_verify.cjs"], check=False, timeout=600, env=env)
    (ARTIFACTS / "driver.log").write_text(driver.stdout + driver.stderr)
    sys.stdout.write(driver.stdout)
    if driver.returncode != 0:
        sys.stderr.write(driver.stderr)
        raise AssertionError("browser verification failed (see driver.log and failure-*.png)")

    # The fixture only answers `state`; the server may also push a default
    # session name, which the fixture refuses. Nothing else may arrive.
    control = docker("exec", CONTAINER, "cat", "/home/tester/control.jsonl").stdout
    commands = {json.loads(line)["cmd"] for line in control.splitlines()}
    assert commands and commands <= {"state", "name"}, commands
    print(f"PASS: image viewer verified against {commit[:12]} (desktop + touch phone)", flush=True)


def cleanup() -> None:
    def save_logs():
        logs = docker("logs", CONTAINER, check=False)
        (ARTIFACTS / "server.log").write_text(logs.stdout + logs.stderr)
    for action in (save_logs, lambda: docker("rm", "-f", CONTAINER, check=False), lambda: shutil.rmtree(TEMP)):
        try:
            action()
        except Exception as err:  # Cleanup must never mask the verification error.
            print(f"Cleanup warning: {err}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    finally:
        cleanup()
        print(f"artifacts={ARTIFACTS}", flush=True)
