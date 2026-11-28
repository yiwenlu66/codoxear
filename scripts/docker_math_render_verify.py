#!/usr/bin/env python3
"""Docker-only math rendering acceptance in the real transcript.

Serves a Pi-format transcript whose assistant message carries the display math
an agent actually writes (`$$` on lines of its own) plus the surrounding inline
math, a fenced block containing `$$`, and a currency range, then reads the
rendered DOM in a real browser at desktop and coarse-pointer phone metrics.

Builds and mounts a clean `git archive HEAD` snapshot read-only, so the proof
belongs to the committed source and the committed `dist/app.bundle.js`.
Artifacts (probe JSON, screenshots, server log) land in
/tmp/codoxear-math-render-results.*
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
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
    PORT = int(os.environ.get("CODOXEAR_MATH_RENDER_PORT", "19691"))
except ValueError:
    raise SystemExit("CODOXEAR_MATH_RENDER_PORT must be an integer") from None
if not 1 <= PORT <= 65535 or PORT == 8743:
    raise SystemExit("Refusing invalid/live port (8743)")
if os.environ.get("CODEXEAR_APP_DIR") or os.environ.get("CODEX_WEB_APP_DIR"):
    raise SystemExit("Refusing host app-dir override")
missing = [name for name in ("git", "tar", "sudo", "docker", "agent-browser") if not shutil.which(name)]
if missing:
    raise SystemExit("Missing required binaries: " + ", ".join(missing))
ARTIFACTS = Path(tempfile.mkdtemp(prefix="codoxear-math-render-results."))
TEMP = Path(tempfile.mkdtemp(prefix="codoxear-math-render-build."))
CONTAINER = f"codoxear-math-render-{os.getpid()}"
SESSION = CONTAINER
IMAGE = "codoxear-math-render:head-snapshot"
BASE = f"http://127.0.0.1:{PORT}"
PASSWORD = "math-render-password"

# The message is the report's own fixture: an agent's display equation with the
# delimiters on their own lines, inline math around it, a fenced block that
# must stay code, a same-line display equation, and a currency range that is
# not math.
MARKDOWN = r"""为什么 ($$ ... $$) 不渲染？Prose that names the delimiters stays prose.

## 从定义看机制

给定真实文本 $x_1,\dots,x_N$，模型给出每个位置的条件概率：

$$
\mathrm{PPL} = \exp\!\left(-\frac{1}{N}\sum_{i=1}^{N}\log p(x_i \mid x_{<i})\right) = \exp(H)
$$

其中 $H$ 是以 nat 为单位的平均交叉熵，$\mathrm{PPL}=e^{\text{loss}}$。

同一行的显示公式：$$\mathrm{BPC} = \frac{H_{\text{bits}}}{\text{bytes per token}}$$

```markdown
$$
\mathrm{fenced} = not\ math
$$
```

价格区间 $72 to $100 不是公式。
"""

FIXTURE = r'''
import json, os, socket
from pathlib import Path
home = Path.home()
socks = home / '.local/share/codoxear/socks'
socks.mkdir(parents=True, exist_ok=True)
log = home / 'math.jsonl'
text = json.loads(Path('/proof/markdown.json').read_text())
rows = [
 {'type':'session','version':3,'id':'math-thread','cwd':'/workspace','timestamp':'2026-11-29T10:00:00Z'},
 {'type':'message','id':'u1','timestamp':'2026-11-29T10:00:00Z','message':{'role':'user','content':[{'type':'text','text':'Show the perplexity equation.'}]}},
 {'type':'message','id':'a1','parentId':'u1','timestamp':'2026-11-29T10:00:01Z','message':{'role':'assistant','model':'fixture-model','stopReason':'stop','content':[{'type':'text','text':text}]}},
]
log.write_text(''.join(json.dumps(row)+'\n' for row in rows))
sock = socks / 'math.sock'
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(str(sock)); server.listen(16)
meta = {'session_id':'math','agent_backend':'pi','owner':'web','broker_pid':os.getpid(),'codex_pid':os.getpid(),'cwd':'/workspace','start_ts':1792749600.0,'log_path':str(log),'control_protocol_version':2,'control_capabilities':{'sync_send':True,'key_write_errors':True}}
sock.with_suffix('.json').write_text(json.dumps(meta))
while True:
 conn, _ = server.accept()
 with conn:
  data = b''
  while not data.endswith(b'\n'):
   chunk = conn.recv(65536)
   if not chunk: break
   data += chunk
  request = json.loads(data)
  with (home / 'control.jsonl').open('a') as out: out.write(json.dumps(request)+'\n')
  response = {'busy':False,'turn_open':False,'queue_len':0,'interrupted_idle':False,'token':None} if request.get('cmd') == 'state' else {'error':'read-only fixture'}
  conn.sendall(json.dumps(response).encode()+b'\n')
'''

PROBE = r'''(() => {
 const md = document.querySelector('.msg.assistant .md');
 const displays = [...md.querySelectorAll('.katex-display')];
 const annotations = [...md.querySelectorAll('annotation[encoding="application/x-tex"]')].map(n => n.textContent);
 const pre = md.querySelector('pre');
 const box = n => n.getBoundingClientRect();
 const paragraphs = [...md.querySelectorAll('p')].map(p => p.textContent);
 return {
  width: innerWidth,
  coarse: matchMedia('(pointer: coarse)').matches,
  pageOverflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
  displayCount: displays.length,
  inlineKatexCount: [...md.querySelectorAll('.katex')].filter(n => !n.closest('.katex-display')).length,
  fallbackCount: md.querySelectorAll('.md-math-fallback').length,
  annotations,
  displays: displays.map(n => {
    const s = getComputedStyle(n);
    return {height: box(n).height, width: box(n).width, scrollWidth: n.scrollWidth,
            clientWidth: n.clientWidth, overflowX: s.overflowX, display: s.display};
  }),
  fenceText: pre ? pre.textContent : null,
  fenceKatex: pre ? pre.querySelectorAll('.katex').length : -1,
  // Rendered paragraphs are the ones that may still hold a literal `$$`, and
  // the ones that may not hold typeset math at all.
  paragraphsWithDollars: paragraphs.filter(t => t.includes('$$')),
  paragraphsWithKatex: [...md.querySelectorAll('p')].filter(n => n.querySelector('.katex')).map(n => n.textContent),
  visibleDollarPairs: (md.textContent.match(/\$\$/g) || []).length,
 };
})()'''


def run(args, *, check=True, timeout=120):
    return subprocess.run([str(a) for a in args], check=check, capture_output=True, text=True, timeout=timeout)


def docker(*args, check=True, timeout=120):
    return run(["sudo", "-n", "docker", *args], check=check, timeout=timeout)


def browser(*args):
    result = run(["agent-browser", "--session", SESSION, *args, "--json"])
    payload = json.loads(result.stdout)
    assert payload.get("success"), payload
    return payload.get("data", {})


def evaluate(js):
    return browser("eval", js).get("result")


def save(name, value):
    (ARTIFACTS / name).write_text(json.dumps(value, indent=2) + "\n")


def main():
    print(f"artifacts={ARTIFACTS}", flush=True)
    TEMP.chmod(0o755)
    (TEMP / "fixture.py").write_text(FIXTURE)
    (TEMP / "markdown.json").write_text(json.dumps(MARKDOWN))
    snapshot = TEMP / "snapshot"
    snapshot.mkdir()
    archive = TEMP / "head.tar"
    run(["git", "-C", ROOT, "archive", "--format=tar", f"--output={archive}", "HEAD"])
    run(["tar", "-xf", archive, "-C", snapshot])
    archive.unlink()
    build = docker("build", "-f", snapshot / "docker/sandbox.Dockerfile", "-t", IMAGE, snapshot, timeout=1200)
    (ARTIFACTS / "docker-build.log").write_text(build.stdout + build.stderr)
    docker("run", "-d", "--name", CONTAINER, "-p", f"127.0.0.1:{PORT}:{PORT}",
           "-e", "HOME=/home/tester", "-e", f"CODEX_WEB_PASSWORD={PASSWORD}",
           "-e", "CODEX_WEB_HOST=0.0.0.0", "-e", f"CODEX_WEB_PORT={PORT}",
           "-e", "PYTHONPATH=/workspace", "-e", "PYTHONDONTWRITEBYTECODE=1",
           "--mount", f"type=bind,src={snapshot},dst=/workspace,readonly",
           "--mount", f"type=bind,src={TEMP},dst=/proof,readonly", IMAGE,
           "bash", "-c", "python3 /proof/fixture.py >/tmp/fixture.log 2>&1 & exec python3 -m codoxear.server")
    for _ in range(120):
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
    unit = docker("exec", CONTAINER, "python3", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                  "tests/test_katex_rendering.py", "tests/test_markdown_renderer_source.py",
                  "tests/test_app_markdown_extended.py")
    (ARTIFACTS / "unit-tests.txt").write_text(unit.stdout + unit.stderr)
    probes = {}
    for device in ("desktop", "phone"):
        if device == "desktop":
            browser("set", "viewport", "1280", "900")
        else:
            # Blink's coarse primary-pointer setting also selects hover:none.
            browser("--args", "--blink-settings=primaryPointerType=2", "set", "device", "iPhone 15 Pro")
        browser("open", BASE)
        browser("fill", "#pw", PASSWORD)
        browser("click", "#loginBtn")
        browser("wait", "#sessions .session")
        if device == "phone":
            browser("click", "#toggleSidebarBtn")
        browser("click", "#sessions .session")
        browser("wait", ".msg.assistant .md .katex-display")
        probe = evaluate(PROBE)
        assert probe["displayCount"] == 2, probe
        assert probe["fallbackCount"] == 0, probe
        # The only `$$` left in visible text are the ones written as prose: the
        # fenced example (2) and the parenthesised delimiter mention (2), and the
        # paragraph naming the delimiters typesets nothing.
        assert probe["visibleDollarPairs"] == 4, probe
        assert probe["paragraphsWithDollars"] == ["为什么 ($$ ... $$) 不渲染？Prose that names the delimiters stays prose."], probe
        assert not any("$$ ... $$" in t for t in probe["paragraphsWithKatex"]), probe
        assert probe["inlineKatexCount"] >= 3, probe
        assert any("x_1,\\dots,x_N" in a for a in probe["annotations"]), probe
        # The display span reached KaTeX whole: `\exp\!` survives (markdown
        # would otherwise eat `\!` as an escaped `!`) and so does `\mid`.
        equation = next(a for a in probe["annotations"] if "\\mathrm{PPL}" in a)
        assert "\\exp\\!\\left(" in equation and "\\mid x_{<i}" in equation, equation
        assert any("\\mathrm{BPC}" in a for a in probe["annotations"]), probe
        for display in probe["displays"]:
            assert display["height"] > 24, display
            assert display["display"] == "block", display
            assert display["overflowX"] == "auto", display
        # Fenced code stays code: literal `$$`, never KaTeX.
        assert "$$" in probe["fenceText"] and "mathrm{fenced}" in probe["fenceText"], probe
        assert probe["fenceKatex"] == 0, probe
        # A wide display equation scrolls inside its own box, never the page.
        assert probe["pageOverflow"] == 0, probe
        if device == "phone":
            assert probe["width"] <= 430 and probe["coarse"], probe
        probes[device] = probe
        save("geometry.json", probes)
        evaluate("document.querySelectorAll('.msg.assistant .md .katex-display')[0].scrollIntoView({block:'center'})")
        browser("screenshot", str(ARTIFACTS / f"{device}-display-math.png"))
        errors = browser("errors")
        save(f"{device}-errors.json", errors)
        assert errors.get("errors", []) == [], errors
        browser("close")
    save("report.json", {"pass": True, "geometry": probes,
                         "displayMath": "two KaTeX display blocks, literal-free prose, fenced $$ untouched"})
    # The fixture only ever answers `state`; the server also pushes the default
    # session name once, which the fixture refuses. Nothing else may arrive.
    control = docker("exec", CONTAINER, "cat", "/home/tester/control.jsonl").stdout
    commands = [json.loads(line)["cmd"] for line in control.splitlines()]
    assert commands, "fixture recorded no control traffic"
    assert set(commands) <= {"state", "name"}, commands
    save("control.json", {"commands": sorted(set(commands)), "count": len(commands)})
    print("PASS: display and inline math render as KaTeX at desktop and coarse-pointer phone", flush=True)


def save_server_logs():
    logs = docker("logs", CONTAINER, check=False)
    (ARTIFACTS / "server.log").write_text(logs.stdout + logs.stderr)


def cleanup():
    # Each action is independent; cleanup must never mask the verification error.
    for action in (save_server_logs,
                   lambda: run(["agent-browser", "--session", SESSION, "close"], check=False),
                   lambda: docker("rm", "-f", CONTAINER, check=False),
                   lambda: shutil.rmtree(TEMP)):
        try:
            action()
        except Exception as err:
            print(f"Cleanup warning: {err}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    finally:
        cleanup()
        print(f"artifacts={ARTIFACTS}", flush=True)
