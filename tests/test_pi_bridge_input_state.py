"""The bridge's `input_state` control op.

The broker needs two facts from *inside* the live Pi TUI to tell a swallowed
prompt from a slow one: whether a blocking `ctx.ui` prompt owns the keyboard,
and what Pi's core input editor still holds. Both are unobservable from the
outside, so the bridge publishes them over its control socket.
"""
from __future__ import annotations

import json
import shutil
import socket
import subprocess
import tempfile
import threading
from pathlib import Path

from codoxear.pi_bridge_control import bridge_input_state

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "codoxear" / "pi_active_session_bridge.ts"


def _bundle(dest: Path) -> None:
    build = subprocess.run(
        [
            "npx",
            "esbuild",
            str(BRIDGE),
            "--bundle",
            "--platform=node",
            "--format=cjs",
            f"--outfile={dest}",
            "--log-level=error",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if build.returncode:
        raise AssertionError(build.stderr or build.stdout)


def _request(sock_path: Path, payload: dict) -> dict:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(5.0)
    try:
        sock.connect(str(sock_path))
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
        return json.loads(buf.split(b"\n", 1)[0].decode("utf-8"))
    finally:
        sock.close()


_EXERCISE = r"""
const fs = require("node:fs");
const bridgeModule = require(process.argv[2]);
const bridge = bridgeModule.default || bridgeModule;
const marker = process.argv[3];
const socketPath = `${marker}.bridge.sock`;
const net = require("node:net");

const handlers = new Map();
const pi = {
  on(name, handler) { handlers.set(name, handler); },
  registerCommand() {},
  getCommands() { return []; },
  getThinkingLevel() { return "off"; },
  getSessionName() { return "input-state-test"; },
  setSessionName() {},
};
bridge(pi);

let editorText = "typed but never submitted";
const ctx = {
  sessionManager: {
    getSessionFile() { return process.env.SESSION_FILE; },
    getSessionId() { return "session"; },
    getCwd() { return "/tmp"; },
  },
  ui: {
    notify() {},
    getEditorText() { return editorText; },
  },
};
handlers.get("session_start")({ type: "session_start", reason: "startup" }, ctx);

function request(payload) {
  return new Promise((resolve, reject) => {
    const socket = net.createConnection(socketPath);
    let buffer = "";
    socket.setEncoding("utf8");
    socket.on("error", reject);
    socket.on("data", (chunk) => {
      buffer += chunk;
      const newline = buffer.indexOf("\n");
      if (newline < 0) return;
      socket.end();
      resolve(JSON.parse(buffer.slice(0, newline)));
    });
    socket.write(`${JSON.stringify(payload)}\n`);
  });
}

(async () => {
  const idle = await request({ op: "input_state" });
  handlers.get("ui_prompt_start")({ type: "ui_prompt_start", kind: "confirm", title: "Trust project?" });
  const blocked = await request({ op: "input_state" });
  handlers.get("ui_prompt_end")({ type: "ui_prompt_end", kind: "confirm", title: "Trust project?" });
  editorText = "";
  const submitted = await request({ op: "input_state" });
  process.stdout.write(`${JSON.stringify({ idle, blocked, submitted, pid: process.pid })}\n`);
  process.exit(0);
})();
"""


def test_input_state_reports_the_dialog_span_and_the_editor_text() -> None:
    with tempfile.TemporaryDirectory() as td:
        temp_dir = Path(td)
        marker = temp_dir / "active.json"
        session_file = temp_dir / "session.jsonl"
        session_file.write_text("", encoding="utf-8")
        bundle = temp_dir / "bridge.cjs"
        exercise = temp_dir / "exercise.cjs"
        _bundle(bundle)
        exercise.write_text(_EXERCISE, encoding="utf-8")

        env = {
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "HOME": str(temp_dir),
            "CODEX_WEB_PI_ACTIVE_SESSION_FILE": str(marker),
            "SESSION_FILE": str(session_file),
        }
        # The injected marker path is only chosen when no broker pid stamp
        # contradicts this process; a leaked stamp would route the bridge to the
        # external registry instead.
        env.pop("CODEX_WEB_PI_BRIDGE_PID", None)
        completed = subprocess.run(
            ["node", str(exercise), str(bundle), str(marker)],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        assert completed.returncode == 0, completed.stderr
        result = json.loads(completed.stdout.strip().splitlines()[-1])

        # Idle: no dialog, and the editor's content is exactly what a probe needs.
        assert result["idle"]["ok"] is True
        assert result["idle"]["uiPrompt"] == {"open": False, "kind": "", "title": ""}
        assert result["idle"]["editorText"] == "typed but never submitted"

        # A blocking extension prompt owns the keyboard: keys injected now are
        # routed to the dialog, which is positive proof they skipped the loop.
        assert result["blocked"]["uiPrompt"] == {"open": True, "kind": "confirm", "title": "Trust project?"}

        # The span closed and a real submit cleared the editor: consumed, and
        # therefore NOT evidence that the prompt was swallowed.
        assert result["submitted"]["uiPrompt"]["open"] is False
        assert result["submitted"]["editorText"] == ""

        caps = json.loads(Path(f"{marker}.caps").read_text(encoding="utf-8"))
        assert caps["bridgeVersion"] == 6
        assert "input-state" in caps["features"]


def test_the_broker_probe_fails_closed_when_the_bridge_cannot_answer() -> None:
    """Every failure mode of the probe is "no evidence", never a verdict."""
    # A short base path: AF_UNIX sun_path is 108 bytes, and this test builds a
    # socket path per reply.
    td = tempfile.mkdtemp(prefix="piis-", dir="/tmp")
    try:
        marker = Path(td) / "a.json"
        # No socket at all: an upgraded broker talking to a Pi whose bridge is
        # not running (or is older than the op).
        assert bridge_input_state(marker, expected_pid=1) is None

        for payload in (
            # A bridge that predates the op.
            {"ok": False, "error": "unknown op", "pid": 1},
            # Another process's bridge.
            {"ok": True, "pid": 2, "editorText": "x", "uiPrompt": {"open": True}},
            # A reply whose editor reading cannot be trusted.
            {"ok": True, "pid": 1, "editorText": 7, "uiPrompt": {"open": False}},
            # A bridge that ignored its own cap and sent a reading too large to
            # compare; the reply itself overflows the client's response budget.
            {"ok": True, "pid": 1, "editorText": "x" * 70000, "uiPrompt": {"open": False}},
            # A reply with no dialog field at all.
            {"ok": True, "pid": 1, "editorText": "kept"},
        ):
            state = _ask_once(marker, payload)
            if payload.get("ok") is not True or payload.get("pid") != 1:
                assert state is None, payload
                continue
            editor = payload.get("editorText")
            if isinstance(editor, str) and len(editor) > 16384:
                # Too big to compare, and too big to even arrive: no evidence.
                assert state is None, payload
                continue
            assert state is not None
            assert state.editor_text == (editor if isinstance(editor, str) else None)
            assert state.ui_prompt_open is False
            assert state.ui_prompt_kind == "" and state.ui_prompt_title == ""

        # A well-formed reply carries the dialog span through.
        state = _ask_once(
            marker,
            {"ok": True, "pid": 1, "editorText": "still here", "uiPrompt": {"open": True, "kind": "confirm", "title": "hi"}},
        )
        assert state is not None
        assert (state.ui_prompt_open, state.ui_prompt_kind, state.ui_prompt_title) == (True, "confirm", "hi")
        assert state.editor_text == "still here"
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _ask_once(marker: Path, payload: dict):
    """Serve exactly one `input_state` request with ``payload`` and probe once."""
    socket_path = Path(f"{marker}.bridge.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    server.listen(1)
    server.settimeout(5.0)

    def serve() -> None:
        try:
            conn, _ = server.accept()
            try:
                conn.recv(65536)
                conn.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            finally:
                conn.close()
        finally:
            server.close()
            try:
                socket_path.unlink()
            except OSError:
                pass

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        return bridge_input_state(marker, expected_pid=1)
    finally:
        thread.join(5.0)


# --- broker policy: when the probe runs, and what it is allowed to conclude ---


def _broker_with_latch(marker: Path, *, text: str = "the swallowed prompt", ui_prompt_open: bool = False):
    import threading

    from codoxear.broker import Broker
    from codoxear.broker_turn_state import State, arm_send_latch

    state = State(
        codex_pid=1,
        pty_master_fd=1,
        cwd="/tmp",
        start_ts=0.0,
        codex_home=Path("/tmp"),
        sessions_dir=Path("/tmp"),
    )
    arm_send_latch(
        state,
        send_id="send-1",
        text=text,
        prev_busy=False,
        prev_turn_open=False,
        ui_prompt_open=ui_prompt_open,
    )
    state.busy = True
    state.turn_open = True
    state.send_latch_activity_ts = 10.0
    state.last_turn_activity_ts = 10.0
    # A warm broker: this process has already produced backend turn activity, so
    # the normal quiet window applies instead of the extended first-send one.
    state.backend_turn_activity_seen = True
    broker = Broker.__new__(Broker)
    broker.state = state
    broker._lock = threading.Lock()
    broker.pi_active_session_marker_path = marker
    return broker, state


def test_the_editor_probe_is_asked_only_once_the_quiet_window_has_elapsed() -> None:
    from codoxear.broker import BUSY_QUIET_SECONDS
    from codoxear.pi_bridge_control import PiInputState
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as td:
        broker, state = _broker_with_latch(Path(td) / "a.json")
        with patch("codoxear.broker.AGENT_BACKEND", "pi"), patch(
            "codoxear.broker.bridge_input_state",
            return_value=PiInputState(editor_text="the swallowed prompt"),
        ) as probe, patch("codoxear.broker._now", return_value=10.0 + BUSY_QUIET_SECONDS - 0.5):
            broker._mark_idle_if_quiet()
            # Still inside the window: silence has not been judged yet, so the
            # bridge is not even asked.
            assert probe.call_count == 0
            assert state.send_verdict is None
            assert state.busy is True

        with patch("codoxear.broker.AGENT_BACKEND", "pi"), patch(
            "codoxear.broker.bridge_input_state",
            return_value=PiInputState(editor_text="the swallowed prompt"),
        ) as probe, patch("codoxear.broker._now", return_value=10.0 + BUSY_QUIET_SECONDS + 0.1):
            broker._mark_idle_if_quiet()
            assert probe.call_count == 1
            assert state.send_verdict == {
                "send_id": "send-1",
                "verdict": "undelivered",
                "reason": "editor_holds_text",
                "ts": 10.0 + BUSY_QUIET_SECONDS + 0.1,
            }


def test_an_empty_editor_after_the_window_is_consumption_not_proof() -> None:
    from codoxear.broker import BUSY_QUIET_SECONDS
    from codoxear.pi_bridge_control import PiInputState
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as td:
        broker, state = _broker_with_latch(Path(td) / "a.json")
        with patch("codoxear.broker.AGENT_BACKEND", "pi"), patch(
            "codoxear.broker.bridge_input_state",
            return_value=PiInputState(editor_text=""),
        ) as probe, patch("codoxear.broker._now", return_value=10.0 + BUSY_QUIET_SECONDS + 0.1):
            broker._mark_idle_if_quiet()
            assert probe.call_count == 1
            assert state.send_verdict["verdict"] == "unconfirmed"
            # The reason carries what the probe learned, so the judgement is
            # auditable from the listing row instead of the broker's terminal.
            assert state.send_verdict["reason"] == "silence:editor-empty"


def test_a_dialog_seen_at_injection_needs_no_probe() -> None:
    from codoxear.broker import BUSY_QUIET_SECONDS
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as td:
        broker, state = _broker_with_latch(Path(td) / "a.json", ui_prompt_open=True)
        with patch("codoxear.broker.AGENT_BACKEND", "pi"), patch(
            "codoxear.broker.bridge_input_state",
        ) as probe, patch("codoxear.broker._now", return_value=10.0 + BUSY_QUIET_SECONDS + 0.1):
            broker._mark_idle_if_quiet()
            assert probe.call_count == 0
            assert state.send_verdict == {
                "send_id": "send-1",
                "verdict": "undelivered",
                "reason": "ui_prompt",
                "ts": 10.0 + BUSY_QUIET_SECONDS + 0.1,
            }


def test_an_accepted_send_is_never_probed() -> None:
    from codoxear.broker import BUSY_QUIET_SECONDS
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as td:
        broker, state = _broker_with_latch(Path(td) / "a.json")
        state.send_latch_accepted = True
        with patch("codoxear.broker.AGENT_BACKEND", "pi"), patch(
            "codoxear.broker.bridge_input_state",
        ) as probe, patch("codoxear.broker._now", return_value=10.0 + BUSY_QUIET_SECONDS + 0.1):
            broker._mark_idle_if_quiet()
            assert probe.call_count == 0
            assert state.send_verdict is None
