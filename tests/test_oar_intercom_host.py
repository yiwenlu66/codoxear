"""OAR intercom integration on the Python side, exercised through a real host.

A real ``codoxear.oar_host`` process talks NDJSON to a fake bridge that speaks
the locked ``set_name`` / ``event.origin`` wire contract, and the server-side
consumers (session-name projection, sidecar refresh, chat projection, busy
reducer, the restate route) read what that host actually wrote.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from codoxear.control_socket import call_control_socket
from codoxear.message_routes import MessageRouteDeps
from codoxear.message_routes import handle_messages_last_user
from codoxear.rollout_chat_batch import _extract_chat_events
from codoxear.rollout_chat_events import _single_chat_event
from codoxear.rollout_idle import _analyze_log_chunk
from codoxear.rollout_idle import _compute_idle_from_log
from codoxear.session_default_name import default_session_name
from codoxear.session_model import Session
from codoxear.session_name_projection import SessionNameProjection
from codoxear.session_name_projection import SessionNameProjectionDeps
from codoxear.session_refresh import SessionRefreshCoordinator

ROOT = Path(__file__).resolve().parents[1]
NATIVE_ID = "fake-native-id"
INTERCOM_TEXT = "**\U0001f4e8 From worker-b**: please rerun the suite"
INTERCOM_ORIGIN = {"kind": "notification", "source": "intercom"}

# Deterministic peer for the locked wire contract. Modes:
#   normal    -- ready at once, set_name acknowledged at once
#   gated     -- ready only once <gate> exists (host stays STARTING until then)
#   slow-name -- set_name acknowledged after 2.5 s
# A prompt runs one human turn; the prompt "then-intercom" is followed by an
# intercom-delivered turn stamped with the notification origin.
FAKE_BRIDGE = r'''
import json, os, sys, threading, time
mode, audit, gate = sys.argv[1], sys.argv[2], sys.argv[3]
lock = threading.Lock()
seq = 0

def emit(message):
    with lock:
        print(json.dumps(message), flush=True)

def event(body, origin=None):
    global seq
    seq += 1
    message = {"t": "event", "seq": seq, "agentPath": [], "body": body}
    if origin is not None:
        message["origin"] = origin
    emit(message)

def turn(text, request_id, reply, origin=None):
    event({"kind": "turn_started", "input": text, "requestId": request_id}, origin)
    emit({"t": "status", "seq": seq, "status": {"kind": "running", "sinceSeq": seq}})
    event({"kind": "text_delta", "text": reply})
    event({"kind": "turn_ended", "outcome": {"kind": "completed"}})
    emit({"t": "status", "seq": seq, "status": {"kind": "idle"}})

for line in sys.stdin:
    command = json.loads(line)
    with open(audit, "a") as stream:
        stream.write(json.dumps(command) + "\n")
    kind = command["t"]
    if kind == "open":
        if mode == "gated":
            deadline = time.monotonic() + 20
            while not os.path.exists(gate) and time.monotonic() < deadline:
                time.sleep(0.01)
        emit({"t": "ready", "sessionId": command["sessionId"] or "fake-native-id",
              "capabilities": {"queue": {"durable": False}}, "refusedOptions": {}})
        emit({"t": "status", "seq": seq, "status": {"kind": "idle"}})
    elif kind == "set_name":
        ack = {"t": "control", "reqSeq": command["seq"], "outcome": "accepted", "seq": 0}
        if mode == "slow-name":
            threading.Timer(2.5, emit, args=(ack,)).start()
        else:
            emit(ack)
    elif kind == "prompt":
        emit({"t": "control", "reqSeq": command["seq"], "outcome": "accepted", "seq": seq + 1,
              "requestId": "human-req-%d" % command["seq"]})
        turn(command["text"], "human-req-%d" % command["seq"], "on it")
        if command["text"] == "then-intercom":
            turn(INTERCOM_TEXT, "intercom-req-1", "rerun done", INTERCOM_ORIGIN)
    elif kind == "dispose":
        emit({"t": "exit", "code": 0})
        sys.exit(0)
'''.replace("INTERCOM_TEXT", repr(INTERCOM_TEXT)).replace("INTERCOM_ORIGIN", repr(INTERCOM_ORIGIN))


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]


class HostRun:
    """One real oar_host process wired to the fake bridge."""

    def __init__(self, app: Path, *, mode: str, session_id: str, cwd: Path, extra: tuple[str, ...] = ()) -> None:
        self.app = app
        self.session_id = session_id
        self.audit = app / f"{session_id}.commands.jsonl"
        self.gate = app / f"{session_id}.gate"
        script = app / "fake_bridge.py"
        if not script.exists():
            script.write_text(FAKE_BRIDGE, encoding="utf-8")
        command = [sys.executable, str(script), mode, str(self.audit), str(self.gate)]
        bootstrap = f"from codoxear.oar_host import main; raise SystemExit(main(bridge_command={command!r}))"
        self.stderr = (app / f"{session_id}.stderr.log").open("w")
        self.proc = subprocess.Popen(
            [sys.executable, "-c", bootstrap, "--session-id", session_id, "--runtime", "antigravity",
             "--cwd", str(cwd), "--app-dir", str(app), *extra],
            cwd=ROOT, stdout=self.stderr, stderr=self.stderr,
        )

    @property
    def sock(self) -> Path:
        return self.app / "socks" / f"{self.session_id}.sock"

    @property
    def sidecar(self) -> dict[str, Any]:
        return json.loads(self.sock.with_suffix(".json").read_text(encoding="utf-8"))

    def transcript(self) -> Path:
        return Path(self.sidecar["log_path"])

    def call(self, request: dict[str, Any], *, timeout: float = 5.0) -> dict[str, Any]:
        return call_control_socket(self.sock, request, timeout_s=timeout)

    def commands(self, kind: str | None = None) -> list[dict[str, Any]]:
        return [row for row in _rows(self.audit) if kind is None or row.get("t") == kind]

    def wait(self, predicate, what: str, *, timeout: float = 8.0) -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                value = predicate()
            except (FileNotFoundError, ConnectionRefusedError, json.JSONDecodeError):
                value = None
            if value:
                return value
            assert self.proc.poll() is None, f"host exited while waiting for {what}: {self.read_stderr()}"
            time.sleep(0.01)
        raise AssertionError(f"timed out waiting for {what}; stderr={self.read_stderr()}")

    def wait_ready(self) -> dict[str, Any]:
        return self.wait(lambda: (state := self.call({"cmd": "state"}))["state"] == "IDLE" and state, "IDLE")

    def read_stderr(self) -> str:
        self.stderr.flush()
        return (self.app / f"{self.session_id}.stderr.log").read_text(encoding="utf-8")

    def shutdown(self) -> None:
        if self.proc.poll() is None:
            try:
                self.call({"cmd": "shutdown"})
                self.proc.wait(timeout=8)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait()
        self.stderr.close()


@pytest.fixture
def app():
    # A short root keeps AF_UNIX socket paths under the 108-byte limit.
    root = Path(tempfile.mkdtemp(prefix="oari-", dir="/tmp"))
    runs: list[HostRun] = []
    yield root, runs
    for run in runs:
        run.shutdown()
    shutil.rmtree(root, ignore_errors=True)


def _start(app, *, mode: str = "normal", session_id: str = "ih", extra: tuple[str, ...] = ()) -> HostRun:
    root, runs = app
    cwd = root / "intercom-repo"
    cwd.mkdir(exist_ok=True)
    run = HostRun(root, mode=mode, session_id=session_id, cwd=cwd, extra=extra)
    runs.append(run)
    run.wait(lambda: run.sock.exists() and run.sock.with_suffix(".json").exists(), "control socket")
    return run


def test_name_control_is_advertised_pending_before_ready_and_forwarded_once_ready(app) -> None:
    run = _start(app, mode="gated")
    assert run.sidecar["state"] == "STARTING"
    assert run.sidecar["session_name_control"] is True

    # Not ready: answered at once as pending (the projection retries in 2 s),
    # and nothing reaches the bridge.
    started = time.monotonic()
    assert run.call({"cmd": "name", "name": "worker-a", "thread_id": "x"}) == {"pending": True, "thread_id": ""}
    assert time.monotonic() - started < 0.5
    assert run.commands("set_name") == []

    run.gate.touch()
    run.wait_ready()
    assert run.call({"cmd": "name", "name": "  worker-a  ", "thread_id": "stale"}) == {
        "ok": True, "name": "worker-a", "thread_id": NATIVE_ID,
    }
    [set_name] = run.commands("set_name")
    assert set_name["name"] == "worker-a" and isinstance(set_name["seq"], int)
    sidecar = run.sidecar
    assert sidecar["session_name"] == "worker-a"
    # Never reported as a backend-observed title: the projection must not adopt it.
    assert "backend_session_name" not in sidecar

    assert run.call({"cmd": "name", "name": ""}) == {"ok": True, "name": "", "thread_id": NATIVE_ID}
    assert [command["name"] for command in run.commands("set_name")] == ["worker-a", ""]
    assert "session_name" not in run.sidecar
    assert run.call({"cmd": "name"}) == {"error": "name required"}
    assert run.call({"cmd": "name", "name": 7}) == {"error": "name required"}

    names = [row["name"] for row in _rows(run.transcript()) if row["type"] == "oar_session_name"]
    assert names == ["worker-a", ""]
    # A name row is not chat and opens no turn.
    assert all(_single_chat_event(row) is None for row in _rows(run.transcript()) if row["type"] == "oar_session_name")


def test_slow_set_name_ack_is_pending_within_the_projection_budget_and_still_lands(app) -> None:
    run = _start(app, mode="slow-name")
    run.wait_ready()

    started = time.monotonic()
    reply = run.call({"cmd": "name", "name": "worker-a"}, timeout=2.0)
    elapsed = time.monotonic() - started
    assert reply == {"pending": True, "thread_id": NATIVE_ID}
    # Inside the projection's 2 s socket timeout, so it is a pending, not a transport failure.
    assert 1.3 <= elapsed < 1.9, elapsed

    # The late acknowledgement is still the bridge accepting the name.
    run.wait(lambda: run.sidecar.get("session_name") == "worker-a", "late set_name acknowledgement")
    # The projection's retry then settles without another slow round trip.
    started = time.monotonic()
    assert run.call({"cmd": "name", "name": "worker-a"}, timeout=2.0) == {"ok": True, "name": "worker-a", "thread_id": NATIVE_ID}
    assert time.monotonic() - started < 0.5
    assert [command["name"] for command in run.commands("set_name")] == ["worker-a"]


class _AliasStore:
    """Mirrors the alias store's contract: "" is an explicit clear, absence is unknown."""

    def __init__(self, sessions: dict[str, Session]) -> None:
        self.sessions = sessions
        self.aliases: dict[str, str] = {}
        self.adoptions: list[tuple[str, str]] = []

    def get(self, session_id: str) -> str:
        return self.aliases.get(session_id, "")

    def cleared(self, session_id: str) -> bool:
        return self.aliases.get(session_id) == ""

    def adopt(self, session_id: str, name: str) -> str:
        self.adoptions.append((session_id, name))
        self.aliases[session_id] = name
        return name

    def assign_default(self, session_id: str) -> str:
        if session_id in self.aliases:
            return self.aliases[session_id]
        name = default_session_name(self.sessions[session_id].cwd, [])
        self.aliases[session_id] = name
        return name


def _server_side(run: HostRun):
    """The server's sidecar refresh + name projection, over the real control socket."""
    sidecar = run.sidecar
    session = Session(
        session_id=run.session_id, thread_id=sidecar["session_id"], broker_pid=sidecar["broker_pid"],
        codex_pid=sidecar["codex_pid"], agent_backend="oar", owned=True, start_ts=sidecar["start_ts"],
        cwd=sidecar["cwd"], log_path=None, sock_path=run.sock,
    )
    sessions = {run.session_id: session}
    lock = threading.RLock()
    store = _AliasStore(sessions)
    applied: dict[str, dict[str, Any]] = {}

    def set_applied(value: dict[str, dict[str, Any]]) -> None:
        applied.clear()
        applied.update(value)

    projection = SessionNameProjection(SessionNameProjectionDeps(
        lock=lock, sessions=lambda: sessions,
        alias_get=store.get, alias_cleared=store.cleared, alias_set=store.adopt,
        alias_assign_default=store.assign_default,
        sock_call=lambda sock, req, **kwargs: call_control_socket(sock, req, **kwargs),
        applied=lambda: applied, set_applied=set_applied,
        save_applied=lambda: None, now=time.time, stderr=None,
    ))
    reconciles: list[dict[str, Any]] = []
    refresh = SessionRefreshCoordinator(
        lock=lock, sessions=lambda: sessions,
        prune_stale_socket_without_metadata=lambda _sid, _sock: None,
        log_invalid_sidecar_metadata=lambda _ctx, _sock, exc: (_ for _ in ()).throw(exc),
        session_transport=lambda **_kw: (None, None, None),
        clean_optional_text=lambda value: value.strip() if isinstance(value, str) and value.strip() else None,
        session_run_settings=lambda **_kw: (None, None, None, None),
        reset_log_caches=lambda _session, _off: None,
        queue_len=lambda _sid: 0, maybe_drain_session_queue=lambda _sid: None,
        reconcile_session_name=lambda sid: reconciles.append(projection.reconcile(sid)) or reconciles[-1],
    )
    return session, store, applied, projection, refresh, reconciles


def test_projection_names_the_oar_bridge_and_renames_without_adopting_or_looping(app) -> None:
    run = _start(app, mode="gated")
    session, store, applied, projection, refresh, reconciles = _server_side(run)

    # Pre-bind: the sidecar still carries the registry id, so nothing is named yet.
    refresh.refresh_session_meta(run.session_id)
    assert session.session_name_control is True
    assert reconciles[-1] == {"ok": True, "backend": "oar", "reason": "no-thread"}
    assert store.aliases == {}

    run.gate.touch()
    run.wait_ready()
    refresh.refresh_session_meta(run.session_id)
    assert session.thread_id == NATIVE_ID
    assert reconciles[-1] == {"ok": True, "backend": "oar", "reason": "applied", "name": "intercom-repo"}
    record = applied[f"oar:{NATIVE_ID}"]
    assert (record["state"], record["name"], record["origin"]) == ("applied", "intercom-repo", "default")
    assert [command["name"] for command in run.commands("set_name")] == ["intercom-repo"]

    store.aliases[run.session_id] = "worker-a"
    assert projection.reconcile(run.session_id) == {"ok": True, "backend": "oar", "reason": "applied", "name": "worker-a"}
    assert run.sidecar["session_name"] == "worker-a"

    # Every later bind/poll trigger is a dictionary hit: no re-push, no adoption.
    for _ in range(3):
        refresh.refresh_session_meta(run.session_id)
        assert reconciles[-1] == {"ok": True, "backend": "oar", "reason": "unchanged", "name": "worker-a"}
    assert [command["name"] for command in run.commands("set_name")] == ["intercom-repo", "worker-a"]
    assert store.adoptions == []
    assert store.aliases[run.session_id] == "worker-a"

    # An explicit clear is projected once and never re-earns a default.
    store.aliases[run.session_id] = ""
    assert projection.reconcile(run.session_id) == {"ok": True, "backend": "oar", "reason": "cleared"}
    refresh.refresh_session_meta(run.session_id)
    assert reconciles[-1] == {"ok": True, "backend": "oar", "reason": "cleared"}
    assert [command["name"] for command in run.commands("set_name")] == ["intercom-repo", "worker-a", ""]
    assert store.aliases[run.session_id] == ""


def test_a_resumed_host_restores_the_transcript_name_to_the_new_bridge(app) -> None:
    first = _start(app, session_id="ih1")
    first.wait_ready()
    assert first.call({"cmd": "name", "name": "worker-a"})["ok"] is True
    transcript = first.transcript()
    first.shutdown()

    # The projection keys the name by transcript identity, which a resume keeps,
    # so it reports "unchanged" and never pushes again: the host must re-apply.
    second = _start(app, session_id="ih2", extra=("--resume", NATIVE_ID, "--log-path", str(transcript)))
    second.wait_ready()
    second.wait(lambda: second.sidecar.get("session_name") == "worker-a", "restored name acknowledgement")
    assert [command["name"] for command in second.commands("set_name")] == ["worker-a"]
    opened = [command["t"] for command in second.commands()]
    assert opened.index("open") < opened.index("set_name")
    # Presence is named from registration, before the native runtime is up.
    [open_command] = second.commands("open")
    assert open_command["name"] == "worker-a" and open_command["sessionId"] == NATIVE_ID
    assert "name" not in first.commands("open")[0]
    names = [row["name"] for row in _rows(transcript) if row["type"] == "oar_session_name"]
    assert names == ["worker-a"]


def _route_last_user(session: Session) -> dict[str, Any]:
    responses: list[tuple[int, dict[str, Any]]] = []
    deps = MessageRouteDeps(
        require_auth=lambda _handler: True,
        set_auth_cookie=lambda _handler: None,
        json_response=lambda _handler, status, payload: responses.append((status, payload)),
        launch_attempt_transcript_for_session_id=lambda _sid: None,
        transcript_export_max_bytes=1,
        transcript_search_max_line_bytes=64 * 1024,
        decode_message_cursor=lambda *a, **k: 0,
        encode_message_cursor=lambda *a, **k: "",
        record_metric=lambda _name, _value: None,
        message_runtime_snapshot=lambda _sid, _session, **_kw: ({}, False, 0, None),
    )

    class _Manager:
        def refresh_session_meta(self, _sid: str) -> None:
            return None

        def get_session(self, _sid: str) -> Session:
            return session

    handle_messages_last_user(SimpleNamespace(), session_id=session.session_id, query="", manager=_Manager(), deps=deps)
    [(status, body)] = responses
    assert status == 200
    return body


def test_intercom_turn_is_persisted_with_origin_rendered_busy_and_skipped_by_restate(app) -> None:
    run = _start(app)
    run.wait_ready()
    assert run.call({"cmd": "send", "text": "then-intercom"})["outcome"] == "accepted"
    transcript = run.transcript()
    run.wait(lambda: sum(row.get("body", {}).get("kind") == "turn_ended" for row in _rows(transcript)) == 2,
             "the intercom turn to end")

    rows = _rows(transcript)
    starts = [row for row in rows if row["type"] == "oar_event" and row["body"]["kind"] == "turn_started"]
    human, intercom = starts
    assert "origin" not in human
    assert intercom["origin"] == INTERCOM_ORIGIN

    # Rendered for the reader as intercom, not the user's words.
    events, _counts, flags, _diag = _extract_chat_events(rows)
    users = [event for event in events if event["role"] == "user"]
    deliveries = [event for event in events if event.get("kind") == "intercom"]
    assert [event["text"] for event in users] == ["then-intercom"]
    assert [(event["intercom_source"], event["text"]) for event in deliveries] == [("worker-b", "please rerun the suite")]
    assert flags["turn_start"] is True

    # The agent really works the intercom turn: it opens busy and closes on turn_ended.
    cut = rows.index(intercom)
    end = next(i for i, row in enumerate(rows) if i > cut and row.get("body", {}).get("kind") == "turn_ended")
    assert _analyze_log_chunk(rows[cut:end])[-1].turn_open is True
    assert _analyze_log_chunk(rows[cut:end + 1])[-1].turn_open is False
    partial = run.app / "partial.jsonl"
    partial.write_text("".join(json.dumps(row) + "\n" for row in rows[: cut + 2]), encoding="utf-8")
    assert _compute_idle_from_log(partial) is False
    assert _compute_idle_from_log(transcript) is True

    # Restate quotes the human request, never the intercom delivery after it.
    session = Session(
        session_id=run.session_id, thread_id=NATIVE_ID, broker_pid=run.proc.pid, codex_pid=0,
        agent_backend="oar", owned=True, start_ts=0.0, cwd=str(run.app), log_path=transcript, sock_path=run.sock,
    )
    body = _route_last_user(session)
    assert body["message"]["text"] == "then-intercom"
