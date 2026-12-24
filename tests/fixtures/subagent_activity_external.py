"""Container-only Pi bridge protocol fixture; no Pi/model dependency.

Two external instances share a live PID and cwd, but only the exact parent log
owns a lifecycle-v3 child. The HTTP server and real browser remain unmocked.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import selectors
import socket
import time

home = Path.home()
external = home / ".local/share/codoxear/external"
external.mkdir(parents=True, exist_ok=True)
root = Path(os.environ["CODEX_WEB_SUBAGENT_RUNS_ROOT"])
run = root / "external-child"
run.mkdir(parents=True, exist_ok=True)
pid = os.getpid()
started = time.time()
process_start = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19]
now = "2026-12-24T00:00:00.000Z"
selector = selectors.DefaultSelector()


def write_log(path: Path, thread: str) -> None:
    rows = [
        {"type": "session", "version": 3, "id": thread, "cwd": "/workspace", "timestamp": now},
        {"type": "message", "id": "u1", "timestamp": now,
         "message": {"role": "user", "content": [{"type": "text", "text": "Delegate an external review."}]}},
        {"type": "message", "id": "a1", "timestamp": now,
         "message": {"role": "assistant", "stopReason": "stop", "model": "parent-model",
                     "content": [{"type": "text", "text": "Parent idle; delegated review continues."}]}},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


for instance, name, log_name in [
    ("0000000000000001", "external-activity-parent", "external-parent.jsonl"),
    ("0000000000000002", "external-activity-sibling", "external-parent-copy.jsonl"),
]:
    path = home / log_name
    write_log(path, name)
    marker = external / f"pi-{pid}-{instance}.json"
    state = {"ok": True, "pid": pid, "instanceId": instance, "processStart": process_start,
             "bridgeVersion": 6, "features": ["send", "state", "interrupt"],
             "startTs": started, "sessionId": name, "sessionFile": str(path),
             "cwd": "/workspace", "name": name, "busy": False, "model": "parent-model"}
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(marker.with_suffix(".bridge.sock")))
    listener.listen(16)
    selector.register(listener, selectors.EVENT_READ, state)
    marker.write_text(json.dumps(state))

status = {"lifecycleArtifactVersion": 3, "runId": "external-child",
          "sessionId": str(home / "external-parent.jsonl"), "mode": "single",
          "state": "running", "pid": pid, "startedAt": int(started * 1000),
          "steps": [{"agent": "external-reviewer", "status": "running",
                     "model": "fixture-provider/external-model", "toolCount": 7,
                     "tokens": {"total": 1234}}]}
(run / "status.json").write_text(json.dumps(status))

while True:
    for key, _ in selector.select():
        state = key.data
        with key.fileobj.accept()[0] as connection:
            data = b""
            while not data.endswith(b"\n"):
                chunk = connection.recv(65536)
                if not chunk:
                    break
                data += chunk
            request = json.loads(data)
            assert request.get("op") == "state", request
            assert request.get("instanceId") == state["instanceId"], request
            busy = state["name"].endswith("parent") and (home / "external-parent-busy").exists()
            if busy != state["busy"]:
                # Keep bridge-owned busy and transcript-owned turn state aligned.
                with Path(state["sessionFile"]).open("a") as log:
                    if busy:
                        message = {"role": "user", "content": [{"type": "text", "text": "Parent working again."}]}
                    else:
                        message = {"role": "assistant", "stopReason": "stop", "model": "parent-model",
                                   "content": [{"type": "text", "text": "Parent settled again."}]}
                    log.write(json.dumps({"type": "message", "id": f"transition-{time.time_ns()}",
                                          "timestamp": now, "message": message}) + "\n")
                state["busy"] = busy
            connection.sendall(json.dumps(state).encode() + b"\n")
