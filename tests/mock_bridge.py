#!/usr/bin/env python3
"""Deterministic NDJSON peer; no Node, network, or agy process."""
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid

mode = sys.argv[1]
audit = Path(sys.argv[2])
seq = 0
lock = threading.RLock()
running = False
turn_cancel = threading.Event()


def emit(message):
    with lock:
        print(json.dumps(message), flush=True)


def event(body):
    global seq
    seq += 1
    emit({"t": "event", "seq": seq, "agentPath": [], "body": body})


def complete(cancel_event):
    global running
    if cancel_event.wait(0.2):
        return
    with lock:
        if not running or cancel_event.is_set():
            return
        event({"kind": "text_delta", "text": "mock stdout: oar-e2e-ok"})
        event({"kind": "tool_call_started", "callId": "mock-call", "tool": "shell", "input": "echo oar-e2e-ok"})
        event({"kind": "tool_call_ended", "callId": "mock-call", "result": "ok", "exitCode": 0,
               "content": [{"type": "text", "text": "oar-e2e-ok\n"}]})
        total = {"input": 100, "output": 20, "cacheRead": 30, "reasoning": 4}
        event({"kind": "usage", "usage": {"tokens": total}})
        emit({"t": "usage", "seq": seq, "total": total})
        emit({"t": "usage", "seq": seq + 1, "total": total})  # Host must also deduplicate.
        event({"kind": "turn_ended", "outcome": {"kind": "completed"}})
        running = False
        emit({"t": "status", "seq": seq, "status": {"kind": "idle", "lastTurnOutcome": {"kind": "completed"}}})


for line in sys.stdin:
    command = json.loads(line)
    with audit.open("a") as stream:
        stream.write(json.dumps(command) + "\n")
    if command["t"] == "open":
        assert command["cwd"] and command["runtime"] in {
            "antigravity", "claude", "codex", "codebuddy", "dsh", "grok", "kimi", "opencode", "qoder", "qwen",
        }
        assert set(command["options"]) <= {"model", "effort"}
        assert os.environ["PATH"].split(os.pathsep)[0] == str(Path.home() / ".local/bin")
        if mode in ("slow", "slow-auth"):
            time.sleep(0.4)
        if mode in ("auth", "slow-auth"):
            emit({"t": "open_failed", "code": "auth_error", "message": "Authentication required"})
            time.sleep(0.3)
            sys.exit(1)
        emit({"t": "ready", "sessionId": command["sessionId"] or "mock-native-id",
              "capabilities": {"queue": {"durable": False}, "attribution": "opaque", "images": False},
              "refusedOptions": {"name": "unsupported"}})
        emit({"t": "status", "seq": seq, "status": {"kind": "idle"}})
        emit({"t": "model", "seq": seq, "model": "mock-model"})
        emit({"t": "effort", "seq": seq, "effort": "high"})
        print("mock bridge diagnostic on stderr", file=sys.stderr, flush=True)
    elif command["t"] == "prompt":
        with lock:
            seq += 1
            control = {"t": "control", "reqSeq": command["seq"], "seq": seq, "requestId": f"mock-request-{uuid.uuid4().hex}"}
            if command["text"] == "crash":
                os._exit(7)
            if command["text"] == "garbage":
                print("not NDJSON", flush=True)
                continue
            if command["text"] == "reject" or running:
                emit({**control, "outcome": "rejected", "code": "busy", "reason": "mock refused"})
                continue
            running = True
            turn_cancel = threading.Event()
            emit({**control, "outcome": "accepted"})
            event({"kind": "turn_started", "input": command["text"], "requestId": control["requestId"]})
            emit({"t": "status", "seq": seq, "status": {"kind": "running", "sinceSeq": seq}})
            if command["text"] != "hold":
                threading.Thread(target=complete, args=(turn_cancel,), daemon=True).start()
    elif command["t"] == "abort":
        with lock:
            seq += 1
            control = {"t": "control", "reqSeq": command["seq"], "seq": seq, "requestId": f"mock-abort-{uuid.uuid4().hex}"}
            if not running:
                emit({**control, "outcome": "rejected", "code": "no_active_turn", "reason": "idle"})
                continue
            turn_cancel.set()
            running = False
            emit({**control, "outcome": "accepted"})
            event({"kind": "turn_ended", "outcome": {"kind": "aborted"}})
            emit({"t": "status", "seq": seq, "status": {"kind": "idle", "lastTurnOutcome": {"kind": "aborted"}}})
    elif command["t"] == "dispose":
        event({"kind": "exited", "code": 0})
        emit({"t": "exit", "code": 0})
        sys.exit(0)
