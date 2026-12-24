#!/usr/bin/env python3
"""Docker-only real-browser proof for the Details dialog's per-row copy control.

The Details dialog renders one row per diagnostics field. Each row that carries
a real value now owns a copy control in its own grid lane:

* fine pointers (mouse) reveal it when the pointer is over the row, and it stays
  out of the way (opacity 0 / no pointer events) otherwise;
* touch has no hover, so the control is always present there;
* activating it copies the row's displayed value — the paste target (a path,
  id, pid, tmux target) — and toasts which row was copied;
* a placeholder row (missing data, rendered "-") has nothing to copy;
* the control lives in its own grid lane, so it never covers the row's text.

Everything is measured in a real Chromium against a real server + broker inside
Docker: an offline stub agent stands in for the backend (PI_BIN), the session is
launched through the New session dialog, and the clipboard is the real
navigator.clipboard (writeText is wrapped only to record what the app handed
it). Desktop runs at 1280x1000 with a fine pointer; the phone pass is a separate
agent-browser session with Chromium's coarse-pointer Blink setting and the
iPhone 15 Pro device descriptor.

Usage: scripts/docker_details_row_copy_verify.py {prepare|verify|stop}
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

ROOT = Path(__file__).resolve().parents[1]
PORT = int(os.environ.get("CODOXEAR_DETAILS_COPY_PORT", "19686"))
ROOT_DIR = Path(os.environ.get("CODOXEAR_DETAILS_COPY_ROOT", f"/tmp/codoxear-details-copy-{PORT}"))
CONTAINER = f"codoxear-details-copy-{PORT}"
DESKTOP_SESSION = f"codoxear-details-copy-{PORT}"
PHONE_SESSION = f"codoxear-details-copy-phone-{PORT}"
IMAGE = os.environ.get("CODOXEAR_DETAILS_COPY_IMAGE", "codoxear-sandbox:latest")
PASSWORD = "docker-details-copy-password"
# A long path on purpose: the value column must wrap it, which is the case the
# row copy control has to stay clear of.
WORKSPACE = (
    "/tmp/ws/details-copy/workspace/directory/named/long/enough/that/this/value/column/"
    "must/wrap/across/at/least/two/lines/in/the/details/dialog"
)
COARSE_ARGS = "--blink-settings=primaryPointerType=2"

ARTIFACTS = ROOT_DIR / "artifacts"
HOME_DIR = ROOT_DIR / "home"


def require_environment() -> None:
    if not __debug__:
        raise SystemExit("Refusing optimized Python: verification requires enabled assertions")
    if PORT == 8743 or not 1 <= PORT <= 65535:
        raise SystemExit(f"Refusing invalid/live port: {PORT}")
    if not str(ROOT_DIR).startswith("/tmp/codoxear-details-copy-"):
        raise SystemExit(f"Refusing non-temporary root: {ROOT_DIR}")
    if os.environ.get("CODEXEAR_APP_DIR") or os.environ.get("CODEX_WEB_APP_DIR"):
        raise SystemExit("Refusing host app-dir override")
    missing = [name for name in ("npx", "sudo", "docker", "agent-browser") if not shutil.which(name)]
    if missing:
        raise SystemExit("Missing required binaries: " + ", ".join(missing))


def run(args: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(args)}\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def build_bundle() -> None:
    """Build the browser bundle from this checkout — never reuse a tracked stale copy."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    run(
        [
            "npx",
            "--yes",
            "esbuild",
            str(ROOT / "codoxear" / "static" / "app.js"),
            "--bundle",
            "--minify",
            "--format=esm",
            f"--outfile={ROOT_DIR / 'app.bundle.js'}",
        ],
        env={**os.environ, "PATH": os.environ["PATH"]},
    )


def prepare() -> None:
    (HOME_DIR / ".local" / "share" / "codoxear").mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    fake_agent = HOME_DIR / "fake-agent"
    fake_agent.write_text(
        "#!/bin/sh\n"
        'case "$1" in --help|-h|--version|-v) echo "fake agent"; exit 0 ;; esac\n'
        'while :; do printf \'AGENT:%s\\n\' "$PWD"; sleep 2; done\n'
    )
    fake_agent.chmod(0o755)
    build_bundle()
    run(
        [
            "sudo",
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            CONTAINER,
            "-p",
            f"127.0.0.1:{PORT}:{PORT}",
            "-e",
            "HOME=/home/tester",
            "-e",
            f"CODEX_WEB_PASSWORD={PASSWORD}",
            "-e",
            "CODEX_WEB_HOST=0.0.0.0",
            "-e",
            f"CODEX_WEB_PORT={PORT}",
            "-e",
            "CODEX_WEB_DEFAULT_AGENT_BACKEND=pi",
            "-e",
            "PI_BIN=/home/tester/fake-agent",
            "-e",
            "PYTHONPATH=/workspace",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-v",
            f"{ROOT}:/workspace:ro",
            "-v",
            f"{HOME_DIR}:/home/tester",
            "-v",
            f"{ROOT_DIR / 'app.bundle.js'}:/workspace/codoxear/static/dist/app.bundle.js:ro",
            "-w",
            "/workspace",
            IMAGE,
            "bash",
            "-c",
            f"mkdir -p '{WORKSPACE}' && exec python3 -m codoxear.server",
        ]
    )
    for _ in range(60):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/me", timeout=2)
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                print(f"ready: http://127.0.0.1:{PORT}/")
                return
        except OSError:
            pass
        time.sleep(0.5)
    raise SystemExit("server never became ready")


def stop() -> None:
    for session in (DESKTOP_SESSION, PHONE_SESSION):
        subprocess.run(["agent-browser", "--session", session, "close"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["sudo", "docker", "rm", "-f", CONTAINER], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class Browser:
    def __init__(self, session: str, extra_env: dict[str, str] | None = None) -> None:
        self.session = session
        self.extra_env = extra_env or {}

    def __call__(self, *args: str) -> str:
        env = {**os.environ, "AGENT_BROWSER_SESSION": self.session, **self.extra_env}
        return run(["agent-browser", *args], env=env)

    def js(self, expression: str):
        out = self("eval", expression, "--json")
        payload = json.loads(out)
        return payload["data"]["result"]

    def wait_js(self, condition: str, *, attempts: int = 120, label: str = "") -> None:
        for _ in range(attempts):
            if self.js(condition) is True:
                return
            time.sleep(0.25)
        raise SystemExit(f"timed out waiting for: {condition} {label}")

    def screenshot(self, name: str) -> None:
        self("screenshot", str(ARTIFACTS / name))


def grant_clipboard(session: str) -> None:
    """Grant clipboard read/write to the browser context (the CLI has no command for it)."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    app_dir = Path(runtime) / "agent-browser" if runtime else Path.home() / ".agent-browser"
    socket_dir = Path(os.environ.get("AGENT_BROWSER_SOCKET_DIR", app_dir))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(15)
        connection.connect(str(socket_dir / f"{session}.sock"))
        connection.sendall(
            json.dumps(
                {
                    "id": "clipboard-permission",
                    "action": "permissions",
                    "permissions": ["clipboard-read", "clipboard-write"],
                    "grant": True,
                }
            ).encode()
            + b"\n"
        )
        with connection.makefile() as stream:
            response = json.loads(stream.readline())
    if not response.get("success"):
        raise RuntimeError(f"clipboard permission grant failed: {response}")


def api_sessions(cookie: str) -> list[dict]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/api/sessions",
        headers={"Cookie": cookie},
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read().decode())["sessions"]


def api_login() -> str:
    body = json.dumps({"password": PASSWORD}).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/api/login",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        raw = response.headers.get("Set-Cookie") or ""
    return raw.split(";", 1)[0]


def session_id_by_alias(cookie: str, alias: str, *, attempts: int = 120) -> str:
    for _ in range(attempts):
        for row in api_sessions(cookie):
            if str(row.get("alias") or "") == alias:
                return row["session_id"]
        time.sleep(0.5)
    raise SystemExit(f"session {alias!r} never appeared in /api/sessions")


def login(browser: Browser) -> None:
    browser("open", f"http://127.0.0.1:{PORT}/")
    browser.wait_js('Boolean(document.getElementById("pw"))')
    browser("fill", "#pw", PASSWORD)
    browser("click", "#loginBtn")
    browser.wait_js('Boolean(document.getElementById("newBtn"))')


ROW_SNAPSHOT = """(() => {
  const rect = (node) => {
    if (!node) return null;
    const r = node.getBoundingClientRect();
    return { x: r.x, y: r.y, w: r.width, h: r.height, right: r.right, bottom: r.bottom };
  };
  const rows = Array.from(document.querySelectorAll('#diagContent .detailsRow'));
  return rows.map((row, index) => {
    const label = row.querySelector('.detailsLabel');
    const value = row.querySelector('.detailsValue');
    const button = row.querySelector('.detailsCopyBtn');
    const style = button ? getComputedStyle(button) : null;
    return {
      index,
      nthChild: index + 1,
      label: label ? label.textContent : '',
      value: value ? value.textContent : '',
      hasButton: Boolean(button),
      title: button ? button.getAttribute('title') : null,
      ariaLabel: button ? button.getAttribute('aria-label') : null,
      buttonType: button ? button.getAttribute('type') : null,
      buttonIcon: button ? Boolean(button.querySelector('svg')) : false,
      opacity: style ? Number(style.opacity) : null,
      pointerEvents: style ? style.pointerEvents : null,
      rowRect: rect(row),
      labelRect: rect(label),
      valueRect: rect(value),
      buttonRect: rect(button),
    };
  });
})()"""

ROW_HEIGHTS = """(() => Array.from(document.querySelectorAll('#diagContent .detailsRow'))
  .map((row) => {
    const r = row.getBoundingClientRect();
    const label = row.querySelector('.detailsLabel');
    return {
      label: label ? label.textContent : '',
      height: Math.round(r.height * 100) / 100,
      hasButton: Boolean(row.querySelector('.detailsCopyBtn')),
    };
  }))()"""

STRIP_COPY_CONTROLS = """(() => {
  document.querySelectorAll('#diagContent .detailsCopyBtn').forEach((node) => node.remove());
  return true;
})()"""

DETAILS_OPEN = """(() => {
  const viewer = document.getElementById('diagViewer');
  const rows = Array.from(document.querySelectorAll('#diagContent .detailsRow'));
  const labelled = (name) => rows.some((row) => {
    const label = row.querySelector('.detailsLabel');
    return label && label.textContent === name;
  });
  return getComputedStyle(viewer).display !== 'none' && labelled('CWD') && labelled('Log');
})()"""


def open_details(browser: Browser, sid: str) -> None:
    browser.js(f"""(() => {{
      const card = document.querySelector('.session[data-session-id="{sid}"]');
      if (!card) return false;
      const title = card.querySelector('.titleText');
      if (title) title.click();
      return true;
    }})()""")
    browser.wait_js('document.getElementById("diagBtn").disabled === false')
    browser("click", "#diagBtn")
    browser.wait_js(DETAILS_OPEN, label="(Details rows loaded)")
    browser("wait", "250")


def activate_row_copy(browser: Browser, nth_child: int) -> None:
    """Reveal a row's copy control with the pointer and click it for real."""
    row_center = browser.js(f"""(() => {{
      const row = document.querySelector('#diagContent > .detailsRow:nth-child({nth_child})');
      if (!row) return null;
      const r = row.getBoundingClientRect();
      return {{ x: r.x + Math.min(60, r.width / 2), y: r.y + r.height / 2 }};
    }})()""")
    assert row_center, "row vanished before the pointer moved to it"
    browser("mouse", "move", str(round(row_center["x"])), str(round(row_center["y"])))
    browser("wait", "220")
    button_center = browser.js(f"""(() => {{
      const button = document.querySelector('#diagContent > .detailsRow:nth-child({nth_child}) .detailsCopyBtn');
      if (!button) return null;
      const r = button.getBoundingClientRect();
      return {{
        x: r.x + r.width / 2,
        y: r.y + r.height / 2,
        opacity: Number(getComputedStyle(button).opacity),
        pointerEvents: getComputedStyle(button).pointerEvents,
      }};
    }})()""")
    assert button_center, "copy button missing on the hovered row"
    browser("mouse", "move", str(round(button_center["x"])), str(round(button_center["y"])))
    browser("mouse", "down")
    browser("mouse", "up")
    browser("wait", "220")


def install_clipboard_recorder(browser: Browser) -> None:
    browser.js("""(() => {
      window.__copied = [];
      const clipboard = navigator.clipboard;
      if (!clipboard || typeof clipboard.writeText !== 'function') return false;
      const original = clipboard.writeText.bind(clipboard);
      clipboard.writeText = (text) => {
        window.__copied.push(String(text));
        return original(text);
      };
      return true;
    })()""")


def copy_controls_add_no_row_height(browser: Browser) -> dict:
    """Prove the control is height-neutral: identical row heights without it."""
    with_controls = browser.js(ROW_HEIGHTS)
    browser.js(STRIP_COPY_CONTROLS)
    browser("wait", "120")
    without_controls = browser.js(ROW_HEIGHTS)
    assert len(with_controls) == len(without_controls) >= 10
    changed = [
        {
            "label": before["label"],
            "withControl": before["height"],
            "withoutControl": after["height"],
        }
        for before, after in zip(with_controls, without_controls)
        if abs(before["height"] - after["height"]) > 0.01
    ]
    return {
        "rows": len(with_controls),
        "changed": changed,
        "sample": with_controls[:6],
        "shortestRow": min(row["height"] for row in with_controls),
    }


def rects_intersect(a: dict, b: dict) -> bool:
    return not (a["right"] <= b["x"] or b["right"] <= a["x"] or a["bottom"] <= b["y"] or b["bottom"] <= a["y"])


def inside(inner: dict, outer: dict) -> bool:
    return (
        inner["x"] >= outer["x"] - 0.5
        and inner["y"] >= outer["y"] - 0.5
        and inner["right"] <= outer["right"] + 0.5
        and inner["bottom"] <= outer["bottom"] + 0.5
    )


def desktop_phase(cookie: str, evidence: dict, checks: dict) -> None:
    browser = Browser(DESKTOP_SESSION)
    login(browser)
    grant_clipboard(DESKTOP_SESSION)
    browser("set", "viewport", "1280", "1000")

    # Launch a session through the New session dialog (real broker, stub agent),
    # then open its Details dialog.
    browser("click", "#newBtn")
    browser.wait_js('getComputedStyle(document.getElementById("newSessionViewer")).display !== "none"')
    browser("fill", "#newSessionCwdInput", WORKSPACE)
    browser("fill", "#newSessionNameInput", "details-copy")
    browser.js("(() => { document.getElementById('newSessionTmuxToggle').checked = false; return true; })()")
    browser("focus", "#newSessionNameInput")
    browser("press", "Control+Enter")
    browser.wait_js('getComputedStyle(document.getElementById("newSessionViewer")).display === "none"')
    sid = session_id_by_alias(cookie, "details-copy")
    browser.wait_js(f'Boolean(document.querySelector(\'.session[data-session-id="{sid}"]\'))')
    open_details(browser, sid)
    evidence["desktopPointer"] = browser.js(
        "(() => ({ fine: matchMedia('(hover: hover) and (pointer: fine)').matches,"
        " coarse: matchMedia('(pointer: coarse)').matches }))()"
    )
    assert evidence["desktopPointer"]["fine"] is True, "desktop context is not a fine pointer"

    rows = browser.js(ROW_SNAPSHOT)
    evidence["desktopRowsInitial"] = rows
    checks["rows-render-with-copy-lane"] = len(rows) >= 10
    checks["every-valued-row-has-a-copy-button"] = all(
        row["hasButton"] == (row["value"] != "-") for row in rows
    )
    checks["placeholder-rows-have-no-copy-button"] = any(not row["hasButton"] for row in rows)
    valued = [row for row in rows if row["hasButton"]]
    checks["copy-buttons-are-labelled-for-their-row"] = all(
        row["title"] == f"Copy {row['label']} value" and row["ariaLabel"] == row["title"]
        for row in valued
    )
    checks["copy-buttons-are-real-buttons-with-the-copy-icon"] = all(
        row["buttonType"] == "button" and row["buttonIcon"] for row in valued
    )

    # Fine pointers: nothing is revealed until the pointer is over a row.
    checks["desktop-buttons-stay-hidden-until-hover"] = all(
        row["opacity"] == 0 and row["pointerEvents"] == "none" for row in valued
    )

    cwd = next(row for row in rows if row["label"] == "CWD")
    session_row = next(row for row in rows if row["label"] == "Session")

    # Hover the CWD row: its control appears, an untouched row's does not.
    row_center = {
        "x": cwd["rowRect"]["x"] + 40,
        "y": cwd["rowRect"]["y"] + cwd["rowRect"]["h"] / 2,
    }
    browser("mouse", "move", str(round(row_center["x"])), str(round(row_center["y"])))
    browser("wait", "250")
    hover_state = browser.js(f"""(() => {{
      const read = (nth) => {{
        const button = document.querySelector('#diagContent > .detailsRow:nth-child(' + nth + ') .detailsCopyBtn');
        if (!button) return null;
        const style = getComputedStyle(button);
        return {{ opacity: Number(style.opacity), pointerEvents: style.pointerEvents }};
      }};
      return {{ hovered: read({cwd['nthChild']}), control: read({session_row['nthChild']}) }};
    }})()""")
    evidence["desktopHoverState"] = hover_state
    checks["hover-reveals-that-rows-copy-button"] = (
        hover_state["hovered"]["opacity"] == 1 and hover_state["hovered"]["pointerEvents"] == "auto"
    )
    checks["hover-leaves-other-rows-hidden"] = (
        hover_state["control"]["opacity"] == 0 and hover_state["control"]["pointerEvents"] == "none"
    )
    browser.screenshot("desktop-hover-cwd-row.png")

    # Click the revealed control: the clipboard gets the row's value exactly.
    install_clipboard_recorder(browser)
    button_center = browser.js(f"""(() => {{
      const button = document.querySelector('#diagContent > .detailsRow:nth-child({cwd['nthChild']}) .detailsCopyBtn');
      const r = button.getBoundingClientRect();
      return {{ x: r.x + r.width / 2, y: r.y + r.height / 2 }};
    }})()""")
    browser("mouse", "move", str(round(button_center["x"])), str(round(button_center["y"])))
    browser("mouse", "down")
    browser("mouse", "up")
    browser("wait", "250")
    click_state = browser.js(
        "(() => ({ copied: window.__copied, toast: document.getElementById('toast').textContent,"
        " open: getComputedStyle(document.getElementById('diagViewer')).display !== 'none' }))()"
    )
    click_state["clipboard"] = browser.js("navigator.clipboard.readText()")
    evidence["desktopClickState"] = click_state
    checks["click-copies-exactly-the-row-value"] = click_state["copied"] == [WORKSPACE]
    checks["click-puts-the-row-value-on-the-real-clipboard"] = click_state["clipboard"] == WORKSPACE
    checks["click-toasts-which-row-was-copied"] = click_state["toast"] == "Copied CWD"
    checks["click-keeps-the-dialog-open"] = click_state["open"] is True

    # The lane keeps the control off the text: measure the longest wrapped value.
    wide_row = max(valued, key=lambda row: len(row["value"]))
    browser.js(f"""(() => {{
      const row = document.querySelector('#diagContent > .detailsRow:nth-child({wide_row['nthChild']})');
      row.scrollIntoView({{ block: 'center' }});
      return true;
    }})()""")
    browser("wait", "200")
    browser("mouse", "move", "640", "8")
    browser("wait", "200")
    wide_geometry = browser.js(f"""(() => {{
      const row = document.querySelector('#diagContent > .detailsRow:nth-child({wide_row['nthChild']})');
      const box = (node) => {{ const r = node.getBoundingClientRect(); return {{ x: r.x, y: r.y, w: r.width, h: r.height, right: r.right, bottom: r.bottom }}; }};
      const value = row.querySelector('.detailsValue');
      return {{
        label: row.querySelector('.detailsLabel').textContent,
        row: box(row),
        value: box(value),
        button: box(row.querySelector('.detailsCopyBtn')),
        lineHeight: parseFloat(getComputedStyle(value).lineHeight),
      }};
    }})()""")
    evidence["desktopWideRowGeometry"] = wide_geometry
    checks["long-row-value-actually-wraps"] = (
        wide_geometry["value"]["h"] >= wide_geometry["lineHeight"] * 1.8
    )
    checks["copy-control-never-covers-the-value-text"] = not rects_intersect(
        wide_geometry["button"], wide_geometry["value"]
    )
    checks["copy-control-stays-inside-its-row"] = inside(wide_geometry["button"], wide_geometry["row"])
    browser.js("(() => { document.getElementById('diagContent').scrollTop = 0; return true; })()")
    browser("wait", "150")

    # Keyboard path: tabbing to a row control must reveal it (mouse clicks never
    # trigger :focus-visible, keyboard focus must) and Enter must copy. Start from
    # the dialog container: the pointer click above left DOM focus on that row's
    # button, and a mouse-focused control deliberately stays hidden.
    browser("mouse", "move", "2", "2")
    browser("wait", "150")
    parked = browser.js(f"""(() => {{
      const button = document.querySelector('#diagContent > .detailsRow:nth-child({cwd['nthChild']}) .detailsCopyBtn');
      const style = getComputedStyle(button);
      return {{
        opacity: Number(style.opacity),
        pointerEvents: style.pointerEvents,
        focused: document.activeElement === button,
      }};
    }})()""")
    evidence["desktopAfterPointerClick"] = parked
    checks["mouse-focused-row-button-does-not-pin-itself-visible"] = (
        parked["opacity"] == 0 and parked["pointerEvents"] == "none"
    )
    browser.js("(() => { document.getElementById('diagViewer').focus(); return true; })()")
    focus_state = None
    tab_presses = 0
    for _ in range(14):
        if browser.js("document.activeElement && document.activeElement.classList.contains('detailsCopyBtn')") is True:
            focus_state = browser.js("""(() => {
              const button = document.activeElement;
              const row = button.closest('.detailsRow');
              const other = Array.from(document.querySelectorAll('#diagContent .detailsRow'))
                .map((r) => r.querySelector('.detailsCopyBtn'))
                .find((b) => b && b !== button);
              const read = (b) => {
                const style = getComputedStyle(b);
                return { opacity: Number(style.opacity), pointerEvents: style.pointerEvents };
              };
              return {
                label: row.querySelector('.detailsLabel').textContent,
                value: row.querySelector('.detailsValue').textContent,
                focused: read(button),
                other: other ? read(other) : null,
              };
            })()""")
            break
        browser("press", "Tab")
        tab_presses += 1
        browser("wait", "80")
    evidence["desktopKeyboardFocus"] = focus_state
    evidence["desktopKeyboardTabs"] = tab_presses
    checks["keyboard-tab-reaches-a-row-copy-button"] = bool(focus_state and tab_presses >= 1)
    checks["keyboard-focus-reveals-a-row-copy-button"] = bool(
        focus_state and focus_state["focused"]["opacity"] == 1 and focus_state["focused"]["pointerEvents"] == "auto"
    )
    checks["keyboard-focus-leaves-other-rows-hidden"] = bool(
        focus_state and focus_state["other"] and focus_state["other"]["opacity"] == 0
    )
    if focus_state:
        browser("press", "Enter")
        browser("wait", "250")
        enter_state = browser.js(
            "(() => ({ copied: window.__copied, toast: document.getElementById('toast').textContent }))()"
        )
        enter_state["clipboard"] = browser.js("navigator.clipboard.readText()")
        evidence["desktopKeyboardEnter"] = enter_state
        checks["keyboard-enter-copies-the-focused-rows-value"] = (
            enter_state["copied"]
            and enter_state["copied"][-1] == focus_state["value"]
            and enter_state["clipboard"] == focus_state["value"]
            and enter_state["toast"] == f"Copied {focus_state['label']}"
        )
    else:
        checks["keyboard-enter-copies-the-focused-rows-value"] = False
    browser.screenshot("desktop-details-keyboard.png")

    # The control is one value line tall and the row's height is unchanged by it.
    row = browser.js(f"""(() => {{
      const row = document.querySelector('#diagContent > .detailsRow:nth-child({cwd['nthChild']})');
      const value = row.querySelector('.detailsValue');
      const button = row.querySelector('.detailsCopyBtn');
      const box = (node) => {{ const r = node.getBoundingClientRect(); return {{ x: r.x, y: r.y, w: r.width, h: r.height, right: r.right, bottom: r.bottom }}; }};
      return {{
        value: box(value),
        button: box(button),
        lineHeight: parseFloat(getComputedStyle(value).lineHeight),
        rowPadding: parseFloat(getComputedStyle(row).paddingTop) + parseFloat(getComputedStyle(row).paddingBottom),
      }};
    }})()""")
    evidence["desktopControlBox"] = row
    # One text line tall: it starts on the value's first line and ends inside
    # it (the control is a line-height chip, not a 32px dialog control).
    checks["copy-control-fits-one-value-line"] = (
        abs(row["button"]["y"] - row["value"]["y"]) <= 1
        and row["button"]["bottom"] <= row["value"]["y"] + row["lineHeight"] + 1
    )
    heights = copy_controls_add_no_row_height(browser)
    evidence["desktopHeights"] = heights
    checks["desktop-row-heights-ignore-the-copy-control"] = not heights["changed"]
    browser("close")


def phone_phase(cookie: str, evidence: dict, checks: dict) -> None:
    browser = Browser(PHONE_SESSION, extra_env={"AGENT_BROWSER_ARGS": COARSE_ARGS})
    browser("open", f"http://127.0.0.1:{PORT}/")
    browser("set", "device", "iPhone 15 Pro")
    browser("reload")
    browser.wait_js('Boolean(document.getElementById("loginBtn"))')
    browser("fill", "#pw", PASSWORD)
    browser("click", "#loginBtn")
    browser.wait_js('Boolean(document.getElementById("newBtn"))')
    grant_clipboard(PHONE_SESSION)
    evidence["phonePointer"] = browser.js(
        "(() => ({ coarse: matchMedia('(pointer: coarse)').matches, hoverNone: matchMedia('(hover: none)').matches,"
        " width: innerWidth, height: innerHeight }))()"
    )
    assert evidence["phonePointer"]["coarse"] is True, "phone context is not a coarse pointer"

    sid = session_id_by_alias(cookie, "details-copy")
    browser("click", "#toggleSidebarBtn")
    browser.wait_js(f'Boolean(document.querySelector(\'.session[data-session-id="{sid}"]\'))')
    browser.js(f"""(() => {{
      const card = document.querySelector('.session[data-session-id="{sid}"]');
      const title = card.querySelector('.titleText');
      if (title) title.click();
      return true;
    }})()""")
    browser.wait_js('document.getElementById("diagBtn").disabled === false')
    browser("click", "#diagBtn")
    browser.wait_js(DETAILS_OPEN, label="(phone Details rows loaded)")
    browser("wait", "250")

    rows = browser.js(ROW_SNAPSHOT)
    evidence["phoneRows"] = rows
    valued = [row for row in rows if row["hasButton"]]
    checks["phone-shows-copy-buttons-without-hover"] = len(valued) >= 10 and all(
        row["opacity"] == 1 and row["pointerEvents"] == "auto" for row in valued
    )
    # The phone layout puts the control on the label line and lets the value
    # span the row beneath it, with nothing overlapping.
    checks["phone-layout-keeps-value-and-control-apart"] = all(
        row["labelRect"]["right"] <= row["buttonRect"]["x"] + 0.5
        and row["buttonRect"]["bottom"] <= row["valueRect"]["y"] + 0.5
        and not rects_intersect(row["buttonRect"], row["valueRect"])
        and inside(row["buttonRect"], row["rowRect"])
        and inside(row["valueRect"], row["rowRect"])
        for row in valued
    )
    checks["phone-control-sits-in-the-rows-reserved-lane"] = all(
        row["valueRect"]["right"] <= row["buttonRect"]["x"]
        and row["labelRect"]["right"] <= row["buttonRect"]["x"]
        for row in valued
    ) and all(
        row["valueRect"]["right"] <= row["rowRect"]["right"] - 43 for row in rows
    )
    phone_heights = copy_controls_add_no_row_height(browser)
    evidence["phoneHeights"] = phone_heights
    checks["phone-row-heights-ignore-the-copy-control"] = not phone_heights["changed"]
    # Reload the dialog: the parity probe removed the controls from the DOM.
    browser.js("(() => { document.getElementById('diagCloseBtn').click(); return true; })()")
    browser("wait", "250")
    browser("click", "#diagBtn")
    browser.wait_js(DETAILS_OPEN, label="(phone Details re-opened)")
    browser("wait", "250")
    browser.screenshot("phone-details.png")

    install_clipboard_recorder(browser)
    cwd = next(row for row in rows if row["label"] == "CWD")
    activate_row_copy(browser, cwd["nthChild"])
    tap_state = browser.js(
        "(() => ({ copied: window.__copied, toast: document.getElementById('toast').textContent,"
        " open: getComputedStyle(document.getElementById('diagViewer')).display !== 'none' }))()"
    )
    tap_state["clipboard"] = browser.js("navigator.clipboard.readText()")
    evidence["phoneTapState"] = tap_state
    checks["phone-activating-the-control-copies-the-row-value"] = tap_state["copied"] == [WORKSPACE]
    checks["phone-copy-lands-on-the-real-clipboard"] = tap_state["clipboard"] == WORKSPACE
    checks["phone-copy-toasts-the-row-name"] = tap_state["toast"] == "Copied CWD"
    checks["phone-copy-keeps-the-dialog-open"] = tap_state["open"] is True
    browser.screenshot("phone-copied-toast.png")
    browser("close")


def verify() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    cookie = api_login()
    evidence: dict = {}
    checks: dict[str, bool] = {}
    try:
        desktop_phase(cookie, evidence, checks)
        phone_phase(cookie, evidence, checks)
    finally:
        log = subprocess.run(
            ["sudo", "docker", "logs", CONTAINER],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        (ARTIFACTS / "server.log").write_text(log.stdout or "")
        stop()
    report = {
        "checks": checks,
        "passed": all(checks.values()),
        "evidence": evidence,
        "residualRisks": [
            "The clipboard is the real navigator.clipboard, wrapped only to record the text the app "
            "submits; the OS clipboard itself is not read back (Chromium needs a read permission grant).",
            "The phone pass activates the control with synthesized pointer events rather than a raw "
            "CDP Input.dispatchTouchEvent tap; the coarse-pointer media query and layout are real.",
            "Rendered diagnostics values come from a stub agent (PI_BIN), not a provider-backed turn.",
            "Row height parity is measured against the same rows with the copy controls removed "
            "from the DOM, not against a stored baseline of the pre-feature build.",
        ],
    }
    (ARTIFACTS / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({"passed": report["passed"], "checks": checks}, indent=2, ensure_ascii=False))
    print(f"artifacts: {ARTIFACTS}")
    if not report["passed"]:
        raise SystemExit("browser contract failed")


def main() -> None:
    require_environment()
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "prepare":
        prepare()
    elif command == "verify":
        verify()
    elif command == "stop":
        stop()
    else:
        print("Usage: docker_details_row_copy_verify.py {prepare|verify|stop}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
