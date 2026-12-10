"""Container-only broker fixture for transcript paging verification.

Registers one fake Pi session (`paging`) whose transcript log holds 700
alternating user/assistant messages (`m1` … `m700`). Every row's text is long
enough to wrap to a second line at desktop width, so the transcript window has
real height: the client's DOM window (~320 rows) is several thousand pixels
deep, which is what makes the upward prepend path and the downward forward-page
path observable at all.

Two invariants matter for the harness:

1. **The turn stays open.** The server derives `busy` from the log, not from the
   broker's opinion (`resolve_runtime_status`: ``busy = not log_idle``), and Pi's
   idle reducer opens a turn on any user row and closes it only on a final
   assistant row. The log therefore ends on the user's unanswered prompt
   (`m700`), which keeps `busy`/`turn_open` true forever. That is what makes the
   client render its in-progress ("working") row at the end of the transcript,
   and the harness reads that row as the client's own statement of where the
   conversation ends. The control socket answers the same `busy: true`
   permanently for the paths that read broker state.

2. **The log is a plain Pi v3 session file**, so the server's real tail / history
   / window readers apply: no compaction rows, no tool calls, no subagent rows —
   only message rows with distinct ids and increasing timestamps.

Any command other than `state` is answered with a benign `{"error":
"unsupported"}` so no UI path can hang waiting on this fixture.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import socket

MESSAGE_COUNT = 700
SESSION_ID = "paging"
THREAD_ID = "paging-thread"
START = datetime(2026, 10, 20, 0, 0, 0, tzinfo=timezone.utc)

_FILLER = (
    "the paging harness keeps the reader anchored while older rows load, so this line "
    "is deliberately long enough to wrap onto a second line at desktop width"
)


def _text(message_id: str, role: str) -> str:
    prefix = f"{message_id} — request: " if role == "user" else f"{message_id} — reply: "
    return (prefix + _FILLER)[:178]


def _row(index: int) -> dict:
    """Message record for a 1-based index.

    Roles alternate; odd ids are assistant rows and even ids are user rows, so
    the final record (`m700`) is a user message and the turn never closes.
    """
    message_id = f"m{index}"
    role = "user" if index % 2 == 0 else "assistant"
    timestamp = (START + timedelta(minutes=index)).isoformat().replace("+00:00", "Z")
    message: dict = {
        "role": role,
        "content": [{"type": "text", "text": _text(message_id, role)}],
    }
    if role == "assistant":
        message["model"] = "provider/parent-model"
        message["stopReason"] = "stop"
    return {
        "type": "message",
        "id": message_id,
        "parentId": None if index == 1 else f"m{index - 1}",
        "timestamp": timestamp,
        "message": message,
    }


home = Path.home()
app_dir = home / ".local" / "share" / "codoxear"
socks_dir = app_dir / "socks"
socks_dir.mkdir(parents=True, exist_ok=True)
sock_path = socks_dir / f"{SESSION_ID}.sock"
meta_path = sock_path.with_suffix(".json")
log_path = home / "paging.jsonl"

rows = [
    {
        "type": "session",
        "version": 3,
        "id": THREAD_ID,
        "cwd": "/workspace",
        "timestamp": START.isoformat().replace("+00:00", "Z"),
    },
]
rows.extend(_row(index) for index in range(1, MESSAGE_COUNT + 1))
log_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

try:
    sock_path.unlink()
except FileNotFoundError:
    pass
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(str(sock_path))
server.listen(16)
pid = os.getpid()
meta = {
    "session_id": SESSION_ID,
    "agent_backend": "pi",
    "owner": "web",
    "broker_pid": pid,
    "codex_pid": pid,
    "cwd": "/workspace",
    "start_ts": 1789103548.0,
    "updated_ts": 1789103548.0,
    "log_path": str(log_path),
    "model_provider": "provider",
    "model": "parent-model",
    "reasoning_effort": "high",
    "control_protocol_version": 2,
    "control_capabilities": {"sync_send": True, "key_write_errors": True},
}
meta_path.write_text(json.dumps(meta), encoding="utf-8")

# The turn is open for the life of the container: the log's last row is the
# user's unanswered prompt and the control socket says the same thing.
STATE = {"busy": True, "turn_open": True, "queue_len": 0, "interrupted_idle": False, "token": None}

while True:
    connection, _ = server.accept()
    with connection:
        data = b""
        while not data.endswith(b"\n"):
            chunk = connection.recv(65536)
            if not chunk:
                break
            data += chunk
        try:
            request = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, TypeError):
            request = {}
        if isinstance(request, dict) and request.get("cmd") == "state":
            response = dict(STATE)
        else:
            response = {"error": "unsupported"}
        connection.sendall(json.dumps(response).encode("utf-8") + b"\n")
