#!/usr/bin/env python3
"""Standalone OAR owner: broker-compatible Unix socket, sidecar, fsynced JSONL."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid

MAX_LINE = 4 * 1024 * 1024
BRIDGE = Path(__file__).resolve().parent / "oar_bridge" / "oar-bridge.mjs"

try:
    from codoxear.agent_backend.oar import OAR_SUPPORTED_RUNTIMES as SUPPORTED_OAR_RUNTIMES
except ImportError:
    # Keep direct `python3 -I oar_host.py` usable without an installed package.
    SUPPORTED_OAR_RUNTIMES = (
        "antigravity", "claude", "codex", "codebuddy", "dsh", "grok", "kimi", "opencode", "qoder", "qwen",
    )

try:
    from codoxear.pi_log import pi_context_token_update as _pi_context_token_update
except ImportError:
    def _pi_context_token_update(*, context_window: int, tokens_in_context: int, as_of=None) -> dict:
        reserved = min(16384, int(context_window))
        max_input = max(int(context_window) - reserved, 0)
        remaining = max(max_input - int(tokens_in_context), 0)
        pct_remaining = int(round((remaining / max_input) * 100.0)) if max_input > 0 else 0
        return {
            "context_window": int(context_window),
            "tokens_in_context": int(tokens_in_context),
            "tokens_remaining": remaining,
            "percent_remaining": pct_remaining,
            "reserved_tokens": reserved,
            "max_input_tokens": max_input,
            "as_of": as_of,
        }


def _bridge_child_setup(parent_pid: int) -> None:
    """Isolate the bridge's process group, but terminate it when its owner dies."""
    os.setsid()
    try:
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        # Non-glibc Linux may not expose prctl; stdin EOF still disposes the bridge.
        pass
    if os.getppid() != parent_pid:
        os.kill(os.getpid(), signal.SIGTERM)


def _resume_seq_offset(log_path: Path) -> int:
    """A native OAR stream restarts its sequence on open; persisted IDs must not."""
    latest = -1
    if log_path.is_file():
        with log_path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                seq = row.get("seq") if isinstance(row, dict) else None
                if isinstance(seq, int) and not isinstance(seq, bool):
                    latest = max(latest, seq)
    return latest + 1


class Host:
    def __init__(self, args, *, bridge_command=None):
        self.args = args
        self.bridge_command = bridge_command if bridge_command is not None else ["node", str(BRIDGE)]
        self.production_bridge = bridge_command is None
        self.lock = threading.RLock()
        self.write_lock = threading.Lock()
        self.done = threading.Event()
        self.ready_event = threading.Event()
        self.state = "STARTING"
        self.error = None
        self.token = None
        self.last_usage_total = None
        self.model = None
        self.effort = None
        self.capabilities = {"send_verdict_arms": False}
        self.status_generation = 0
        self.optimistic = False
        self.next_seq = 0
        self.pending = {}
        self.dispose_requested = False
        self.shutdown_deadline = None
        self.ended = False
        self.returncode = 1
        self.proc = None
        self.sock_path = args.app_dir / "socks" / f"{args.session_id}.sock"
        self.sidecar_path = self.sock_path.with_suffix(".json")
        self.log_path = args.log_path if args.log_path is not None else args.app_dir / "sessions" / "oar" / f"{args.session_id}.jsonl"
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.sock_path.exists() or self.sidecar_path.exists():
            raise RuntimeError("session ID already has a socket/sidecar; choose a new ID")
        self.seq_offset = _resume_seq_offset(self.log_path) if args.log_path is not None else 0
        self.transcript = self.log_path.open("a" if args.log_path is not None else "x", encoding="utf-8")
        self.metadata = {
            "session_id": args.session_id, "agent_backend": "oar", "oar_runtime": args.runtime,
            "owner": "web", "cwd": str(args.cwd), "start_ts": time.time(),
            "log_path": str(self.log_path), "sock_path": str(self.sock_path),
            "broker_pid": os.getpid(), "codex_pid": 0, "sessiond_pid": None,
            "launch_id": os.environ.get("CODEX_WEB_LAUNCH_ID"),
            "spawn_nonce": os.environ.get("CODEX_WEB_SPAWN_NONCE"),
            "control_protocol_version": 2, "control_capabilities": {"sync_send": True},
            "model": args.model, "reasoning_effort": args.effort,
            "resume_session_id": args.resume,
            "oar_session_id": args.resume,
        }
        self.save_sidecar()
        self.handlers = {
            "state": self.state_handler, "tail": lambda _: ({"tail": ""}, None),
            "send": self.send_handler, "shutdown": lambda _: ({"ok": True}, self.dispose),
            "keys": self.keys_handler, "settings": self.unsupported, "name": self.unsupported,
        }

    def row(self, kind, **fields):
        # Caller holds the host lock; each complete row reaches disk before state publication.
        self.transcript.write(json.dumps({"type": kind, "ts": time.time(), **fields}, ensure_ascii=False) + "\n")
        self.transcript.flush()
        os.fsync(self.transcript.fileno())

    def save_sidecar(self):
        value = {**self.metadata, "state": self.state, "capabilities": self.capabilities}
        if self.error is not None:
            value["error"] = self.error
        temporary = self.sidecar_path.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.sidecar_path)

    def set_state(self, state):
        if self.state not in ("ERROR", "DISPOSED") and state != self.state:
            self.state = state
            self.save_sidecar()
            if state in ("IDLE", "RUNNING", "ERROR", "DISPOSED"):
                self.ready_event.set()

    def fail(self, message, code="bridge_crash"):
        with self.lock:
            if self.error is None:
                self.error = message
                self.row("oar_error", code=code, message=message, fatal=True)
            self.state = "ERROR"
            self.save_sidecar()
            self.ready_event.set()

    def send_wire(self, message):
        line = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
        if len(line) - 1 > MAX_LINE:
            raise ValueError("command exceeds 4 MiB")
        with self.write_lock:
            if self.proc is None or self.proc.poll() is not None:
                raise RuntimeError("bridge is not running")
            self.proc.stdin.write(line)
            self.proc.stdin.flush()

    def handle_wire(self, message):
        if not isinstance(message, dict):
            raise ValueError("bridge message must be an object")
        with self.lock:
            kind = message.get("t")
            if kind == "ready":
                self.metadata["oar_session_id"] = message["sessionId"]
                self.metadata["session_id"] = message["sessionId"]
                self.capabilities = {**message["capabilities"], "send_verdict_arms": False}
                self.metadata["refusedOptions"] = message["refusedOptions"]
                self.row("oar_session_open", sessionId=message["sessionId"], runtime=self.args.runtime, cwd=str(self.args.cwd),
                         capabilities=self.capabilities)
                self.set_state("OPEN")
            elif kind == "event":
                self.row("oar_event", seq=self.seq_offset + message["seq"], agentPath=message["agentPath"], body=message["body"])
                body = message.get("body")
                if not message.get("agentPath") and isinstance(body, dict) and body.get("kind") == "usage":
                    usage = body.get("usage")
                    context = usage.get("context") if isinstance(usage, dict) else None
                    if isinstance(context, dict):
                        tok = context.get("tokens")
                        cw = context.get("contextWindow")
                        if (isinstance(tok, int) and not isinstance(tok, bool) and tok >= 0
                                and isinstance(cw, int) and not isinstance(cw, bool) and cw > 0):
                            self.token = _pi_context_token_update(context_window=cw, tokens_in_context=tok)
            elif kind == "status":
                self.status_generation += 1
                status = message["status"]["kind"]
                if status not in ("running", "idle"):
                    raise ValueError(f"unknown status: {status}")
                self.optimistic = False
                self.set_state("RUNNING" if status == "running" else "IDLE")
            elif kind == "usage":
                total = message["total"]
                if total is not None and total != self.last_usage_total:
                    self.last_usage_total = total
                    self.row("oar_usage", seq=self.seq_offset + message["seq"], total=total)
                    self.token = total
            elif kind in ("model", "effort"):
                setattr(self, kind, message[kind])
                self.metadata["model" if kind == "model" else "reasoning_effort"] = message[kind]
                self.row("oar_settings", model=self.model, effort=self.effort)
                self.save_sidecar()
            elif kind == "control":
                pending = self.pending.get(message["reqSeq"])
                if pending is not None:
                    response = {"queued": False, "queue_len": 0,
                                **{k: message[k] for k in ("outcome", "seq", "requestId") if k in message}}
                    if message["outcome"] == "accepted":
                        response["ok"] = True
                    if message["outcome"] == "rejected":
                        response.update(code=message["code"], reason=message["reason"],
                                        error=f"{message['code']} — rejected by runtime")
                        if pending.get("optimistic") and self.status_generation == pending["generation"]:
                            self.optimistic = False
                            self.set_state(pending["previous"])
                    pending["response"] = response
                    pending["done"].set()
            elif kind in ("open_failed", "error"):
                self.fail(message["message"], message["code"])
            elif kind == "exit":
                if message["code"] != 0:
                    self.fail(f"bridge announced exit {message['code']}")
            elif kind not in ("models", "auth"):
                raise ValueError(f"unknown bridge message: {kind}")

    def finish(self, code):
        with self.lock:
            if self.ended:
                return
            if code != 0 and self.error is None:
                self.fail(f"bridge exited with code {code}")
            reason = "bridge_crash" if self.error else "disposed" if self.dispose_requested else "bridge_exit"
            self.row("oar_session_end", reason=reason, code=code)
            self.ended = True
            self.returncode = 1 if self.error else 0
            if self.error is None:
                self.set_state("DISPOSED")
            self.ready_event.set()
            for pending in self.pending.values():
                if "response" not in pending:
                    pending["response"] = {"error": self.error or "bridge exited", "commit_unknown": True}
                    pending["done"].set()
            # On error without an explicit dispose, keep the socket alive so the
            # server can still list and delete the failed session.  dispose() will
            # set done when the server triggers a shutdown.
            if self.error is None or self.dispose_requested:
                self.done.set()

    def read_bridge(self):
        try:
            while True:
                line = self.proc.stdout.readline(MAX_LINE + 2)
                if not line:
                    break
                if not line.endswith(b"\n") or len(line) - 1 > MAX_LINE:
                    raise ValueError("bridge line exceeds 4 MiB or is unterminated")
                self.handle_wire(json.loads(line))
        except Exception as exc:
            traceback.print_exc()
            self.fail(str(exc))
            self.proc.terminate()
        finally:
            try:
                code = self.proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                self.fail("bridge did not exit after stdout closed")
                self.proc.kill()
                code = self.proc.wait()
            self.finish(code)

    def state_handler(self, _request):
        with self.lock:
            response = {"busy": self.state == "RUNNING", "queue_len": 0, "token": self.token,
                        "interrupted_idle": False, "state": self.state,
                        "ready": self.state in ("IDLE", "RUNNING"), "capabilities": self.capabilities,
                        "model": self.model, "effort": self.effort}
            if self.error:
                response["error"] = self.error
            return response, None

    @staticmethod
    def unsupported(_request):
        return {"error": "unsupported"}, None

    def send_handler(self, request):
        text = request.get("text")
        if not isinstance(text, str) or not text.strip():
            return {"error": "text required"}, None
        with self.lock:
            wait_for_ready = self.state in ("STARTING", "OPEN") and not self.dispose_requested
        if wait_for_ready:
            # The bridge reader needs the lock to publish readiness or failure.
            self.ready_event.wait(15.0)
        with self.lock:
            if self.state not in ("IDLE", "RUNNING") or self.dispose_requested:
                return {"error": self.error or "session not ready"}, None
            self.next_seq += 1
            seq = self.next_seq
            pending = {"done": threading.Event(), "previous": self.state,
                       "generation": self.status_generation, "optimistic": True}
            self.pending[seq] = pending
            self.optimistic = True
            self.set_state("RUNNING")
            try:
                self.send_wire({"t": "prompt", "seq": seq, "text": text, "inputId": str(uuid.uuid4())})
            except Exception as exc:
                self.pending.pop(seq)
                self.fail(str(exc), "oar_error")
                return {"error": str(exc), "commit_unknown": True}, None
        pending["done"].wait(30)
        with self.lock:
            self.pending.pop(seq, None)
            return pending.get("response", {"error": "control acknowledgement timed out", "commit_unknown": True}), None

    def keys_handler(self, request):
        if request.get("interrupt") is not True:
            return {"error": "unsupported"}, None
        with self.lock:
            if self.state not in ("IDLE", "RUNNING") or self.dispose_requested:
                return {"error": self.error or "session not ready"}, None
            self.next_seq += 1
            seq = self.next_seq
            pending = {"done": threading.Event(), "previous": self.state,
                       "generation": self.status_generation, "optimistic": False}
            self.pending[seq] = pending
            try:
                self.send_wire({"t": "abort", "seq": seq})
            except Exception as exc:
                self.pending.pop(seq, None)
                self.fail(str(exc), "oar_error")
                return {"error": str(exc)}, None
        pending["done"].wait(5)
        with self.lock:
            self.pending.pop(seq, None)
            response = pending.get("response")
            if response is None:
                return {"error": "abort acknowledgement timed out"}, None
            if response.get("outcome") == "accepted":
                return {"ok": True, **{k: response[k] for k in ("outcome", "seq", "requestId") if k in response}}, None
            return {"error": response.get("error") or "abort rejected",
                    **{k: response[k] for k in ("outcome", "code", "reason", "seq", "requestId") if k in response}}, None

    def dispose(self):
        with self.lock:
            if self.dispose_requested or self.done.is_set():
                return
            self.dispose_requested = True
            self.shutdown_deadline = time.monotonic() + 12
            try:
                self.send_wire({"t": "dispose"})
            except Exception as exc:
                self.fail(str(exc))
                if self.proc is not None and self.proc.poll() is None:
                    self.proc.terminate()
                else:
                    # Bridge already dead (error-linger path); signal the serve loop to exit.
                    self.done.set()

    def connection(self, conn):
        # Exactly one newline-delimited request/reply per connection, like control_socket.py.
        action = None
        try:
            conn.settimeout(35)
            with conn.makefile("rb") as stream:
                line = stream.readline(MAX_LINE + 2)
                if not line:
                    return
                if len(line) - 1 > MAX_LINE or not line.endswith(b"\n"):
                    response = {"error": "line_too_large"}
                else:
                    request = json.loads(line)
                    if not isinstance(request, dict):
                        response = {"error": "invalid request"}
                    else:
                        command = request.get("cmd")
                        handler = self.handlers.get(command) if isinstance(command, str) else None
                        response, action = handler(request) if handler else ({"error": "unknown cmd"}, None)
                conn.sendall((json.dumps(response) + "\n").encode("utf-8"))
                if action:
                    action()
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass
        except Exception:
            try:
                conn.sendall((json.dumps({"error": "exception", "trace": traceback.format_exc()}) + "\n").encode())
            except OSError:
                pass
        finally:
            conn.close()

    def run(self):
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        bound = False
        try:
            server.bind(str(self.sock_path))
            bound = True
            os.chmod(self.sock_path, 0o600)
            server.listen(16)
            server.settimeout(0.2)
            env = os.environ.copy()
            env["PATH"] = str(Path.home() / ".local" / "bin") + os.pathsep + env.get("PATH", "")
            try:
                if self.production_bridge and not (BRIDGE.parent / "node_modules" / "@botiverse" / "oar").is_dir():
                    raise RuntimeError(f"OAR dependencies missing; run npm ci in {BRIDGE.parent}")
                parent_pid = os.getpid()
                self.proc = subprocess.Popen(
                    self.bridge_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=None, env=env, cwd=str(BRIDGE.parent),
                    preexec_fn=(lambda: _bridge_child_setup(parent_pid)) if sys.platform == "linux" else None,
                    start_new_session=sys.platform != "linux",
                )
                threading.Thread(target=self.read_bridge, daemon=True, name="oar-events").start()
                options = {key: getattr(self.args, key) for key in ("model", "effort") if getattr(self.args, key)}
                self.send_wire({"t": "open", "runtime": self.args.runtime, "cwd": str(self.args.cwd),
                                "sessionId": self.args.resume, "options": options})
            except Exception as exc:
                self.fail(str(exc), "spawn_failed")
                if self.proc is None:
                    self.finish(1)
                else:
                    self.proc.terminate()
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, lambda _sig, _frame: self.dispose())
            while not self.done.is_set():
                if self.shutdown_deadline and time.monotonic() > self.shutdown_deadline:
                    self.fail("bridge disposal timed out")
                    self.proc.kill()
                    self.shutdown_deadline = None
                try:
                    conn, _ = server.accept()
                except socket.timeout:
                    continue
                threading.Thread(target=self.connection, args=(conn,), daemon=True).start()
            return self.returncode
        finally:
            server.close()
            if bound:
                self.sock_path.unlink(missing_ok=True)
            if self.proc is not None:
                for stream in (self.proc.stdin, self.proc.stdout):
                    if stream:
                        stream.close()
            self.transcript.close()


def main(*, bridge_command=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--runtime", required=True, choices=list(SUPPORTED_OAR_RUNTIMES))
    parser.add_argument("--cwd", required=True, type=lambda value: Path(value).expanduser().resolve())
    parser.add_argument("--resume")
    parser.add_argument("--log-path", type=lambda value: Path(value).expanduser().resolve(), default=None)
    parser.add_argument("--model")
    parser.add_argument("--effort")
    parser.add_argument("--app-dir", type=lambda value: Path(value).expanduser().resolve(),
                        default=Path.home() / ".local/share/codoxear")
    args = parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9_-]{1,80}", args.session_id) is None:
        parser.error("session ID must contain 1–80 letters, digits, underscores or hyphens")
    if not args.cwd.is_dir():
        parser.error("cwd is not a directory")
    try:
        return Host(args, bridge_command=bridge_command).run()
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
