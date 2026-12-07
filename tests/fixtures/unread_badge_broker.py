"""Synthetic Pi logs + Unix control sockets for the unread REAL-UI verifier.

Runs only in its dedicated sandbox container. The private driver socket is
not part of the app: it appends native rows, flips broker state, simulates a
terminal /new or resume binding, and restarts only the server subprocess.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import http.client
import json
import os
from pathlib import Path
import socket
import socketserver
import subprocess
import sys
import threading
import time


HOME = Path.home()
ROOT = HOME / "unread-fixture"
SOCKS = HOME / ".local/share/codoxear/socks"
ADMIN = ROOT / "driver.sock"
PORT = 19698


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def text(content: str) -> list[dict]:
    return [{"type": "text", "text": content}]


class Broker(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


class ControlHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        session = self.server.session
        self.connection.settimeout(2)
        try:
            cmd = json.loads(self.rfile.readline(64 * 1024)).get("cmd")
            if cmd == "state":
                busy = session.busy
                result = {"busy": busy, "turn_open": busy, "queue_len": 0,
                          "interrupted_idle": False, "token": None}
            elif cmd == "name":
                result = {"ok": True, "thread_id": session.thread}
            else:
                print(f"fixture unexpected broker command: {cmd!r}", flush=True)
                result = {"error": "fixture does not execute backend commands"}
            self.wfile.write(json.dumps(result).encode() + b"\n")
        except (OSError, ValueError):
            # The real server may close a timed-out or superseded state probe.
            pass


@dataclass
class Session:
    registry_id: str
    thread: str
    start: float
    cwd: Path
    log: Path
    previous: str | None = None
    sequence: int = 0
    busy: bool = False
    broker: Broker | None = None

    @property
    def sock(self) -> Path:
        return SOCKS / f"{self.registry_id}.sock"

    def write(self, *rows: dict) -> None:
        with self.log.open("a", encoding="utf-8") as output:
            output.write("".join(json.dumps(row) + "\n" for row in rows))

    def header(self, *, ts: float | None = None) -> None:
        self.write({"type": "session", "version": 3, "id": self.thread,
                    "cwd": str(self.cwd), "timestamp": iso(self.start if ts is None else ts)})

    def row(self, payload: dict, *, ts: float | None = None, **extra: object) -> dict:
        self.sequence += 1
        row_id = f"{self.thread}-{self.sequence}"
        row = {"type": "message", "id": row_id, "parentId": self.previous,
               "timestamp": iso(time.time() if ts is None else ts), "message": payload, **extra}
        self.previous = row_id
        return row

    def reply(self, label: str, *, ts: float | None = None, body: str = "") -> None:
        self.write(self.row({"role": "user", "content": text(f"Request for {label}.")}, ts=ts),
                   self.row({"role": "assistant", "stopReason": "stop", "model": "fixture-model",
                             "content": text(label + body)}, ts=ts))

    def tools(self) -> None:
        call = {"type": "toolCall", "id": "fixture-inspect-1", "name": "read",
                "arguments": {"path": "preview.md"}}
        commentary_call = {**call, "id": "fixture-inspect-2"}
        self.write(
            self.row({"role": "user", "content": text("Inspect the fixture without answering yet.")}),
            self.row({"role": "assistant", "stopReason": "toolUse", "content": [call]}),
            self.row({"role": "toolResult", "toolCallId": call["id"], "toolName": "read",
                      "content": text("Synthetic tool output.")}),
            self.row({"role": "assistant", "stopReason": "toolUse",
                      "content": text("Beta intermediate commentary.") + [commentary_call]}),
            self.row({"role": "toolResult", "toolCallId": commentary_call["id"], "toolName": "read",
                      "content": text("Synthetic second tool output.")}),
        )

    def internal(self) -> None:
        self.write(
            {"type": "model_change", "id": "beta-model-change", "timestamp": iso(time.time()),
             "provider": "fixture", "modelId": "fixture-model"},
            {"type": "thinking_level_change", "id": "beta-effort-change", "timestamp": iso(time.time()),
             "thinkingLevel": "low"},
            {"type": "custom_message", "customType": "agent_internal_delivery",
             "id": "beta-internal-message", "timestamp": iso(time.time()),
             "content": "Internal delivery sentinel", "display": True},
            # A final-shaped record with explicit internal transport metadata
            # catches classifiers that only inspect role + text + stopReason.
            self.row({"role": "assistant", "stopReason": "stop", "content": text("Internal final sentinel")},
                     metadata={"source": "intercom"}),
        )

    def publish(self) -> None:
        meta = self.sock.with_suffix(".json")
        pending = meta.with_suffix(".tmp")
        bound = self.log.is_file()
        pending.write_text(json.dumps({
            "session_id": self.thread if bound else None, "agent_backend": "pi", "owner": "web",
            "broker_pid": os.getpid(), "codex_pid": os.getpid(), "cwd": str(self.cwd),
            "start_ts": self.start, "log_path": str(self.log) if bound else None, "model_provider": "fixture",
            "model": "fixture-model", "control_protocol_version": 2,
            "control_capabilities": {"sync_send": True, "key_write_errors": True},
        }), encoding="utf-8")
        pending.replace(meta)

    def register(self) -> None:
        # Discovery scans sockets, not sidecars. Publish the full binding first
        # so a scan cannot observe a socket without metadata (or a partial log).
        self.publish()
        self.broker = Broker(str(self.sock), ControlHandler)
        self.broker.session = self
        threading.Thread(target=self.broker.serve_forever, kwargs={"poll_interval": .05}, daemon=True).start()

    def unregister(self) -> None:
        if self.broker is not None:
            self.broker.shutdown()
            self.broker.server_close()
        self.sock.unlink(missing_ok=True)
        self.sock.with_suffix(".json").unlink()


class Fixture:
    def __init__(self) -> None:
        from PIL import Image

        SOCKS.mkdir(parents=True)
        self.sessions: dict[str, Session] = {}
        self.server: subprocess.Popen | None = None
        for i, registry_id in enumerate(("alpha", "beta", "gamma", "delta-old")):
            cwd = ROOT / registry_id
            cwd.mkdir(parents=True)
            start = time.time() - 3600 + 100 * i
            thread = f"{registry_id}-thread"
            session = Session(registry_id, thread, start, cwd, ROOT / f"{thread}.jsonl")
            session.header()
            if registry_id == "beta":
                for n in range(1, 56):
                    session.reply(f"Beta historical answer {n:02d}.", ts=start + n,
                                  body="\n\n" + "\n\n".join(f"Synthetic paragraph {p}." for p in range(5)))
            else:
                session.reply(f"{registry_id} historical answer.", ts=start + 1)
            session.register()
            self.sessions[registry_id] = session
        alpha = self.sessions["alpha"]
        # The real file viewer queries changed files even for plain images.
        # Keep this workspace a synthetic Git repo so that route succeeds.
        subprocess.run(["git", "init", "-q", "--initial-branch=main", str(alpha.cwd)], check=True)
        Image.new("RGB", (96, 64), "#b0624e").save(alpha.cwd / "fixture.png")
        (alpha.cwd / "preview.md").write_text("# Unread fixture file preview\n", encoding="utf-8")

    def restart(self) -> dict:
        old_pid = None
        if self.server is not None:
            old_pid = self.server.pid
            self.server.terminate()
            try:
                self.server.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.server.kill()
                self.server.wait(timeout=2)
        self.server = subprocess.Popen([sys.executable, "-m", "codoxear.server"])
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if self.server.poll() is not None:
                raise RuntimeError(f"server exited {self.server.returncode}")
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=.5)
            try:
                conn.request("GET", "/api/me")
                response = conn.getresponse()
                if response.status == 401:
                    return {"old_pid": old_pid, "new_pid": self.server.pid, "broker_pid": os.getpid()}
            except OSError:
                pass
            finally:
                conn.close()
            time.sleep(.1)
        raise RuntimeError("sandbox server did not answer unauthenticated /api/me with 401")

    def action(self, request: dict) -> dict:
        op = request["op"]
        if op == "ping":
            return {"pid": self.server.pid, "broker_pid": os.getpid()}
        if op == "restart":
            return self.restart()
        registry_id = request["id"]
        if op == "fresh":
            cwd = ROOT / registry_id
            cwd.mkdir()
            thread = f"{registry_id}-thread"
            session = Session(registry_id, thread, time.time(), cwd, ROOT / f"{thread}.jsonl")
            if "label" in request:
                session.header()
                session.reply(request["label"])
            session.register()
            self.sessions[registry_id] = session
            return {"id": registry_id, "thread": thread}
        session = self.sessions[registry_id]
        if op == "bind-first":
            if session.log.exists():
                raise ValueError(f"{registry_id} already has a transcript")
            session.header()
            session.reply(request["label"])
            session.publish()
        elif op == "reply":
            session.reply(request["label"], body=request.get("body", ""))
        elif op == "tools":
            session.tools()
        elif op == "internal":
            session.internal()
        elif op == "busy":
            session.busy = request["value"]
            if request.get("turn"):
                # A final at log EOF projects idle even when the broker says
                # busy. Open (or abort) a genuine subsequent Pi turn.
                message = ({"role": "user", "content": text("A later request still in progress.")}
                           if session.busy else {"role": "assistant", "stopReason": "aborted", "content": []})
                session.write(session.row(message))
        elif op == "new":
            session.thread += "-replacement"
            session.log = ROOT / f"{session.thread}.jsonl"
            session.previous, session.sequence = None, 0
            # Simulate /new plus a fast first turn before any discovery pass
            # can see the replacement identity. Keep the old broker start.
            session.header(ts=time.time())
            session.reply(request["label"])
            session.publish()
        elif op == "resume":
            old = session.registry_id
            session.unregister()
            session.registry_id = request["replacement"]
            session.start = time.time()
            session.register()
            del self.sessions[old]
            self.sessions[session.registry_id] = session
        else:
            raise ValueError(f"unknown fixture operation: {op}")
        return {"id": session.registry_id, "thread": session.thread}


class AdminHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        request = json.loads(self.rfile.readline())
        print(f"fixture driver {json.dumps(request)}", flush=True)
        response = self.server.fixture.action(request)
        self.wfile.write(json.dumps(response).encode() + b"\n")


def main() -> None:
    if not Path("/.dockerenv").exists() or os.environ.get("CODOXEAR_UNREAD_FIXTURE") != "1":
        raise SystemExit("This fixture may run only in the unread verifier Docker container")
    if sys.argv[1:] == ["control"]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(25)
            sock.connect(str(ADMIN))
            sock.sendall(sys.stdin.buffer.read().rstrip(b"\n") + b"\n")
            result = sock.makefile("rb").readline()
            if not result:
                raise SystemExit("fixture command returned no result (see container log)")
            sys.stdout.buffer.write(result)
        return
    fixture = Fixture()
    print(f"fixture ready: {fixture.restart()}", flush=True)
    with socketserver.UnixStreamServer(str(ADMIN), AdminHandler) as admin:
        admin.fixture = fixture
        admin.serve_forever()


if __name__ == "__main__":
    main()
