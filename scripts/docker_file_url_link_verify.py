#!/usr/bin/env python3
"""Docker-only real-browser regression for `file://` transcript file references.

An agent writes an absolute path as a `file://` URL — `[config.json](file:///…)`,
`` [`Type`](file:///…/connection.ts#L73-L82) ``, or the same URL in prose. Those
must render as Codoxear's inline file links (the treatment a bare absolute path
already gets) and open the file viewer, at the anchored line when there is one,
instead of collapsing into plain `label (file:///…)` text.

Builds and mounts a clean git archive HEAD snapshot read-only (ignoring local
edits); a socket fixture owns the transcript, so no backend credentials are
needed. A remote-authority file URL must stay inert and http(s) links must keep
their normal anchor. Artifacts stay in /tmp/codoxear-file-url-link-results.*.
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
    PORT = int(os.environ.get("CODOXEAR_FILE_URL_LINK_PORT", "19692"))
except ValueError:
    raise SystemExit("CODOXEAR_FILE_URL_LINK_PORT must be an integer") from None
if not 1 <= PORT <= 65535 or PORT == 8743:
    raise SystemExit("Refusing invalid/live port (8743)")
if os.environ.get("CODEXEAR_APP_DIR") or os.environ.get("CODEX_WEB_APP_DIR"):
    raise SystemExit("Refusing host app-dir override")
missing = [name for name in ("git", "tar", "sudo", "docker", "agent-browser") if not shutil.which(name)]
if missing:
    raise SystemExit("Missing required binaries: " + ", ".join(missing))
ARTIFACTS = Path(tempfile.mkdtemp(prefix="codoxear-file-url-link-results."))
TEMP = Path(tempfile.mkdtemp(prefix="codoxear-file-url-link-build."))
CONTAINER = f"codoxear-file-url-link-{os.getpid()}"
SESSION = CONTAINER
IMAGE = "codoxear-file-url-link:head-snapshot"
BASE = f"http://127.0.0.1:{PORT}"
PASSWORD = "file-url-link-password"

CONFIG_FILE = {"permissions": "yolo", "runtimeUpdates": "automatic", "enabledTools": []}
CONNECTION_LINES = [
    f'export const filler_{index}: string = "line {index + 1}";'
    if index + 1 != 73
    else 'export class MARKER_LINE_73_AntigravityAcpConnection { constructor() {} }'
    for index in range(140)
]
MARKDOWN = "\n".join(
    [
        'Enabled Pi-tools-only mode by setting `"enabledTools": []` in '
        "[config.json](file:///proof/config.json):",
        "",
        "```json",
        json.dumps(CONFIG_FILE, indent=2),
        "```",
        "",
        "Restart Pi for it to take effect—"
        "[`AntigravityAcpConnection`](file:///proof/connection.ts#L73-L82) reads "
        "`config.json` once when spawning the ACP process, so the currently warm "
        "session won't pick it up until restart.",
        "",
        "A prose reference such as file:///proof/config.json must link too; a "
        "remote file URL such as file://fileserver/share/x.ts stays inert, "
        "[remote](file://fileserver/share/x.ts) names another host, and a "
        "[normal docs link](https://github.com/yiwenlu66/codoxear) keeps working.",
    ]
)
# A socket fixture owns only an idle transcript and records every control call.
FIXTURE = r'''
import json, os, socket
from pathlib import Path
home = Path.home()
socks = home / '.local/share/codoxear/socks'
socks.mkdir(parents=True, exist_ok=True)
log = home / 'file-url.jsonl'
text = json.loads(Path('/proof/markdown.json').read_text())
rows = [
 {'type':'session','version':3,'id':'file-url-thread','cwd':'/workspace','timestamp':'2026-12-04T10:00:00Z'},
 {'type':'message','id':'u1','timestamp':'2026-12-04T10:00:00Z','message':{'role':'user','content':[{'type':'text','text':'Review the restart note.'}]}},
 {'type':'message','id':'a1','parentId':'u1','timestamp':'2026-12-04T10:00:01Z','message':{'role':'assistant','model':'fixture-model','stopReason':'stop','content':[{'type':'text','text':text}]}},
]
log.write_text(''.join(json.dumps(row)+'\n' for row in rows))
sock = socks / 'file-url.sock'
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(str(sock)); server.listen(16)
meta = {'session_id':'file-url','agent_backend':'pi','owner':'web','broker_pid':os.getpid(),'codex_pid':os.getpid(),'cwd':'/workspace','start_ts':1792749600.0,'log_path':str(log),'control_protocol_version':2,'control_capabilities':{'sync_send':True,'key_write_errors':True}}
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
# The transcript's link state after the async candidate upgrade settles.
PROBE_LINKS = r'''(() => {
 const md = document.querySelector('.msg.assistant .md');
 const anchors = [...md.querySelectorAll('a')];
 return {
  href: location.href,
  chatPresent: !!document.querySelector('#chatInner'),
  fileLinks: [...md.querySelectorAll('a[data-file-path]')].map(a => ({
    text: a.textContent,
    path: a.getAttribute('data-file-path'),
    kind: a.getAttribute('data-file-kind'),
    line: a.getAttribute('data-file-line'),
    href: a.getAttribute('href'),
  })),
  fileSchemeAnchors: anchors.filter(a => (a.getAttribute('href') || '').startsWith('file:')).map(a => a.getAttribute('href')),
  candidatesLeft: [...md.querySelectorAll('[data-candidate-file-path]')].map(n => n.getAttribute('data-candidate-file-path')),
  remoteProse: md.textContent.includes('file://fileserver/share/x.ts stays inert'),
  remoteFallback: md.textContent.includes('remote (file://fileserver/share/x.ts)'),
  remoteAnchor: anchors.some(a => (a.getAttribute('href') || '').includes('fileserver')),
  httpsAnchor: (() => {
    const a = anchors.find(n => (n.getAttribute('href') || '') === 'https://github.com/yiwenlu66/codoxear');
    return a ? {href: a.getAttribute('href'), target: a.getAttribute('target'), rel: a.getAttribute('rel'), text: a.textContent} : null;
  })(),
  staleFallbackText: md.textContent.includes('(file:///proof'),
 };
})()'''
# The open file viewer's loaded document, including which lines Monaco painted.
PROBE_VIEWER = r'''(() => {
 const visible = (n) => !!n && getComputedStyle(n).display !== 'none' && n.getBoundingClientRect().width > 0 && n.getBoundingClientRect().height > 0;
 const input = document.querySelector('#filePickerInput');
 const status = document.querySelector('#fileStatus');
 return {
  viewerOpen: visible(document.querySelector('#fileViewer')),
  path: input ? input.value : null,
  statusLine: status ? status.textContent : null,
  mode: [...document.querySelectorAll('#fileModeDiffBtn, #fileModePreviewBtn')].filter(b => b.classList.contains('active')).map(b => b.id),
  monacoLines: [...document.querySelectorAll('#fileDiff .monaco-editor .view-line')].map(n => n.textContent),
  plainText: (document.querySelector('#fileDiff') || {}).textContent || '',
 };
})()'''


def run(args, *, check=True, timeout=120):
    return subprocess.run([str(a) for a in args], check=check, capture_output=True, text=True, timeout=timeout)


def docker(*args, check=True, timeout=120):
    return run(["sudo", "-n", "docker", *args], check=check, timeout=timeout)


def browser(*args):
    result = run(["agent-browser", "--session", SESSION, *args, "--json"], check=False)
    if result.returncode != 0:
        raise AssertionError(f"agent-browser {args} failed rc={result.returncode}: {result.stdout.strip()} {result.stderr.strip()}")
    payload = json.loads(result.stdout)
    assert payload.get("success"), payload
    return payload.get("data", {})


def evaluate(js):
    return browser("eval", js).get("result")


def wait_js(expression, timeout=60):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = evaluate(expression)
        if last:
            return last
        time.sleep(0.2)
    raise AssertionError(f"timed out waiting for {expression!r}; last={last!r}")


def save(name, value):
    (ARTIFACTS / name).write_text(json.dumps(value, indent=2) + "\n")


def login_and_open_session(device):
    if device == "desktop":
        browser("set", "viewport", "1280", "900")
    else:
        # set device only changes metrics in this agent-browser version; Blink's
        # coarse primary pointer also selects hover:none, like a real phone.
        browser("--args", "--blink-settings=primaryPointerType=2", "set", "device", "iPhone 15 Pro")
    browser("open", BASE)
    browser("fill", "#pw", PASSWORD)
    browser("click", "#loginBtn")
    browser("wait", "#sessions .session")
    if device == "phone":
        browser("click", "#toggleSidebarBtn")
    browser("click", "#sessions .session")
    browser("wait", ".msg.assistant .md")
    wait_js("document.querySelectorAll('.msg.assistant .md a[data-file-path]').length >= 3", timeout=90)


def assert_link_surface(device):
    probe = evaluate(PROBE_LINKS)
    save(f"{device}-links.json", probe)
    assert probe["chatPresent"], probe
    assert not probe["href"].rstrip("/").endswith("file:"), probe
    assert not probe["staleFallbackText"], probe
    assert probe["fileSchemeAnchors"] == [], probe
    assert probe["remoteAnchor"] is False, probe
    assert probe["remoteProse"] is True, probe
    assert probe["remoteFallback"] is True, probe
    # Every absolute reference upgraded; a bare `config.json` mention stays a
    # candidate unless the session has exactly one file with that name, which is
    # the pre-existing bare-name rule.
    assert [p for p in probe["candidatesLeft"] if p.startswith("/") or "://" in p] == [], probe
    assert probe["httpsAnchor"] == {
        "href": "https://github.com/yiwenlu66/codoxear",
        "target": "_blank",
        "rel": "noreferrer noopener",
        "text": "normal docs link",
    }, probe
    links = probe["fileLinks"]
    assert links[0] == {"text": "config.json", "path": "/proof/config.json", "kind": "text", "line": None, "href": "#"}, probe
    assert links[1] == {"text": "AntigravityAcpConnection", "path": "/proof/connection.ts", "kind": "text", "line": "73", "href": "#"}, probe
    prose_url = [link for link in links if link["text"].startswith("file://")]
    assert prose_url == [
        {"text": "file:///proof/config.json", "path": "/proof/config.json", "kind": "text", "line": None, "href": "#"}
    ], probe
    # The code-span `config.json` mention is a bare name: it resolves only once
    # the session has recorded exactly one file with that basename, which the
    # desktop pass's reads do (pre-existing bare-name rule), so a later pass may
    # show it upgraded to the same file.
    extras = [link for link in links if link not in [links[0], links[1]] + prose_url]
    assert all(
        link == {"text": "config.json", "path": "/proof/config.json", "kind": "text", "line": None, "href": "#"}
        for link in extras
    ), probe
    assert 3 <= len(links) <= 4, probe
    return probe


def assert_viewer(device, marker, path_suffix, label):
    view = wait_js(
        "(() => { const n = document.querySelector('#fileViewer'); "
        "return !!n && getComputedStyle(n).display !== 'none' && "
        "document.querySelectorAll('#fileDiff .monaco-editor .view-line').length > 0; })()"
    )
    view = evaluate(PROBE_VIEWER)
    save(f"{device}-viewer-{label}.json", view)
    assert view["viewerOpen"], view
    assert (view["path"] or "").endswith(path_suffix), view
    # Monaco lays text out with non-breaking spaces; compare against the
    # file's real text.
    painted = "\n".join(view["monacoLines"]).replace("\u00a0", " ")
    assert marker in painted, view
    assert "file://" not in painted, view
    # A `#L73-L82` anchor opens at its start line: the marker only paints when
    # the viewport actually jumped there.
    return view


def main():
    print(f"artifacts={ARTIFACTS}", flush=True)
    TEMP.chmod(0o755)
    (TEMP / "fixture.py").write_text(FIXTURE)
    (TEMP / "markdown.json").write_text(json.dumps(MARKDOWN))
    (TEMP / "config.json").write_text(json.dumps(CONFIG_FILE, indent=2) + "\n")
    (TEMP / "connection.ts").write_text("\n".join(CONNECTION_LINES) + "\n")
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
    # Same-commit unit coverage runs inside the container so the snapshot's own
    # tests, not the editable checkout's, back the browser claims below.
    unit = docker("exec", CONTAINER, "python3", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                  "tests/test_markdown_file_url_refs.py", "tests/test_markdown_mention_refs.py",
                  "tests/test_markdown_cjk_autolink.py")
    (ARTIFACTS / "unit-tests.txt").write_text(unit.stdout + unit.stderr)

    login_and_open_session("desktop")
    assert_link_surface("desktop")
    # Click the line-anchored reference: the viewer must open that exact file at
    # line 73, which is far enough down that the marker can only be painted by
    # the jump itself.
    # One id per click: reusing an id would match the previous anchor too and
    # the click helper refuses an ambiguous selector.
    evaluate("document.querySelectorAll('.msg.assistant .md a[data-file-path]')[1].id='file-url-connection'")
    browser("click", "#file-url-connection")
    assert_viewer("desktop", "MARKER_LINE_73", "connection.ts", "connection-line-73")
    browser("screenshot", str(ARTIFACTS / "desktop-viewer-line-73.png"))
    browser("click", "#fileCloseBtn")
    wait_js("getComputedStyle(document.querySelector('#fileViewer')).display === 'none'")
    # The plain link opens the same viewer on its own file, and the app is still
    # the page that received the click (no navigation away from the transcript).
    evaluate("document.querySelectorAll('.msg.assistant .md a[data-file-path]')[0].id='file-url-config'")
    browser("click", "#file-url-config")
    assert_viewer("desktop", '"runtimeUpdates": "automatic"', "config.json", "config")
    browser("screenshot", str(ARTIFACTS / "desktop-viewer-config.png"))
    browser("click", "#fileCloseBtn")
    after = evaluate("(() => ({href: location.href, chat: !!document.querySelector('#chatInner'), txt: document.querySelector('#msg') ? true : false}))()")
    save("desktop-after-clicks.json", after)
    assert after["chat"] and after["txt"], after
    errors = browser("errors")
    save("desktop-errors.json", errors)
    assert errors.get("errors", []) == [], errors
    browser("close")

    # A phone taps the same reflink; the coarse-pointer surface must reach the
    # same viewer (the transcript's file links are ordinary anchors, but a
    # viewport-specific rule could still strand them).
    login_and_open_session("phone")
    probe = assert_link_surface("phone")
    assert evaluate("matchMedia('(pointer: coarse)').matches") is True
    evaluate("document.querySelectorAll('.msg.assistant .md a[data-file-path]')[1].id='file-url-phone-connection'")
    browser("click", "#file-url-phone-connection")
    assert_viewer("phone", "MARKER_LINE_73", "connection.ts", "connection-line-73")
    browser("screenshot", str(ARTIFACTS / "phone-viewer-line-73.png"))
    errors = browser("errors")
    save("phone-errors.json", errors)
    assert errors.get("errors", []) == [], errors
    browser("close")

    control = docker("exec", CONTAINER, "cat", "/home/tester/control.jsonl").stdout
    commands = [json.loads(line)["cmd"] for line in control.splitlines()]
    # Reading the transcript must never send, interrupt, or queue anything; the
    # session-name projection may still try to title the fixture session.
    assert not {"send", "interrupt", "enqueue", "queue"} & set(commands), commands
    save("report.json", {"pass": True, "desktop": True, "phone": True, "brokerMutations": 0})
    print("PASS: file:// links render as inline file links and open the viewer "
          "(line-anchored and plain), on desktop and a coarse-pointer phone", flush=True)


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
