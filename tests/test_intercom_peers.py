"""Behavioral tests for intercom peer completion against a fake pi-intercom broker.

The fake speaks the broker's real wire format (4-byte big-endian length + JSON)
and mirrors the broker behaviors the observer depends on: `register` echoes the
session id and puts the session in the registry, `list` returns the whole
registry (requester included), `unregister`/EOF remove it, and everything else
is silent. Switches on the fake reproduce the failure modes measured against the
real broker: a stopped broker that accepts and never answers, slow replies,
frames split into single bytes, interleaved broadcast traffic.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import struct
import threading
import time
from types import SimpleNamespace
from typing import Any
import uuid

import pytest

import codoxear.intercom_peers as peers_module
from codoxear.file_routes import FileGetRouteDeps
from codoxear.file_routes import handle_file_get_route
from codoxear.file_search import file_search_score
from codoxear.intercom_peers import ID_PREFIX_MIN_CHARS
from codoxear.intercom_peers import OBSERVER_MODEL
from codoxear.intercom_peers import PEERS_LIMIT
from codoxear.intercom_peers import UNNAMED_LABEL
from codoxear.intercom_peers import PeerCompletion
from codoxear.intercom_peers import clear_intercom_peer_cache
from codoxear.intercom_peers import collect_intercom_peers
from codoxear.intercom_peers import complete_intercom_peers
from codoxear.intercom_peers import intercom_socket_path
from codoxear.intercom_peers import submit_intercom_peers


PEER_FIELDS = {"id", "short_id", "name", "label", "completion", "completion_kind", "cwd", "same_cwd", "model", "status"}
SESSION_CWD = "/work/a"


def selected(**overrides) -> SimpleNamespace:
    values = dict(thread_id="", codex_pid=0, broker_pid=0, agent_backend="pi", cwd=SESSION_CWD)
    values.update(overrides)
    return SimpleNamespace(**values)


def raw_frame(payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + payload


def frame(message: object) -> bytes:
    return message if isinstance(message, bytes) else raw_frame(json.dumps(message).encode("utf-8"))


def wait_for(condition, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


class _Hangup(Exception):
    pass


class FakeBroker:
    def __init__(self, directory: Path) -> None:
        self.path = str(directory / "b.sock")
        self.registry: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.log: list[tuple] = []
        self.listed: list[list[dict]] = []
        self.reply_delay = 0.0
        self.silent = False
        self.drip = False
        self.coalesce = False
        self.close_after: str | None = None
        self.registered_reply = lambda sid: [{"type": "registered", "sessionId": sid, "features": ["extension-bus-v1"]}]
        self.sessions_reply = lambda infos, request_id: [{"type": "sessions", "requestId": request_id, "sessions": infos}]
        self._connections: list[socket.socket] = []
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(self.path)
        self._server.listen(32)
        threading.Thread(target=self._accept_loop, daemon=True).start()

    # -- test-facing helpers
    def add_peer(self, session_id: str, name: str | None = None, *, cwd: str = SESSION_CWD, model: str = "claude-opus-4",
                 pid: int = 1000, status: str | None = "idle") -> dict:
        info = {"id": session_id, "cwd": cwd, "model": model, "pid": pid, "startedAt": 1, "lastActivity": 1, "trustedLocal": True}
        if name is not None:
            info["name"] = name
        if status is not None:
            info["status"] = status
        with self.lock:
            self.registry[session_id] = info
        return info

    def events(self, kind: str) -> list[tuple]:
        return [entry for entry in list(self.log) if entry[0] == kind]

    def close(self) -> None:
        try:
            self._server.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._server.close()
        for conn in list(self._connections):
            try:
                conn.close()
            except OSError:
                pass

    # -- broker behaviour
    def _accept_loop(self) -> None:
        while True:
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            self._connections.append(conn)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    @staticmethod
    def _read(conn: socket.socket, buffer: bytearray):
        while True:
            if len(buffer) >= 4:
                (length,) = struct.unpack(">I", bytes(buffer[:4]))
                if len(buffer) >= 4 + length:
                    body = bytes(buffer[4 : 4 + length])
                    del buffer[: 4 + length]
                    return json.loads(body)
            chunk = conn.recv(65536)
            if not chunk:
                return None
            buffer += chunk

    def _send(self, conn: socket.socket, frames: list) -> None:
        data = b"".join(frame(item) for item in frames)
        if self.drip:
            for index in range(len(data)):
                conn.sendall(data[index : index + 1])
        else:
            conn.sendall(data)

    def _serve(self, conn: socket.socket) -> None:
        buffer = bytearray()
        observer: str | None = None
        try:
            while True:
                message = self._read(conn, buffer)
                if message is None:
                    return
                kind = message.get("type")
                if kind == "register":
                    requested = message.get("sessionId")
                    observer = requested if isinstance(requested, str) and requested else str(uuid.uuid4())
                    info = dict(message["session"])
                    info.update(id=observer, trustedLocal=True)
                    with self.lock:
                        self.registry[observer] = info
                    self.log.append(("register", dict(message["session"]), requested))
                    if self.close_after == "register":
                        return
                    if self.silent:
                        continue
                    time.sleep(self.reply_delay)
                    frames = self.registered_reply(observer)
                    if self.coalesce:
                        frames = [*frames, {"type": "session_joined", "session": {"id": "late-peer"}}]
                    self._send(conn, frames)
                elif kind == "list":
                    self.log.append(("list", message["requestId"]))
                    if self.close_after == "list":
                        return
                    if self.silent:
                        continue
                    time.sleep(self.reply_delay)
                    with self.lock:
                        infos = [dict(info) for info in self.registry.values()]
                    self.listed.append(infos)
                    self._send(conn, self.sessions_reply(infos, message["requestId"]))
                elif kind == "unregister":
                    self.log.append(("unregister", observer))
                    with self.lock:
                        if observer is not None:
                            self.registry.pop(observer, None)
        except OSError:
            pass
        finally:
            with self.lock:
                if observer is not None:
                    self.registry.pop(observer, None)
            self.log.append(("closed", observer))
            try:
                conn.close()
            except OSError:
                pass


@pytest.fixture(autouse=True)
def isolated_intercom(tmp_path_factory, monkeypatch):
    """No test may reach the developer's real broker or a stale cache."""
    monkeypatch.setenv("CODOXEAR_OAR_INTERCOM_SOCKET", str(tmp_path_factory.mktemp("nobroker", numbered=True) / "none.sock"))
    monkeypatch.delenv("PI_CODING_AGENT_DIR", raising=False)
    clear_intercom_peer_cache()
    yield
    clear_intercom_peer_cache()


@pytest.fixture
def broker(tmp_path_factory, monkeypatch):
    fake = FakeBroker(tmp_path_factory.mktemp("icb", numbered=True))
    monkeypatch.setenv("CODOXEAR_OAR_INTERCOM_SOCKET", fake.path)
    yield fake
    fake.close()


def complete(query: str = "", session: SimpleNamespace | None = None, **kwargs) -> PeerCompletion:
    return complete_intercom_peers(session or selected(), query=query, **kwargs)


def by_id(result: PeerCompletion) -> dict[str, dict[str, Any]]:
    return {peer["id"]: peer for peer in result.peers}


# ---- The observer's protocol exchange --------------------------------------


def test_observer_registers_unnamed_and_marked_lists_and_unregisters_before_closing(broker):
    broker.add_peer("pi-session-1111", name="alpha")
    result = complete()

    assert result.status == "ok"
    assert [peer["id"] for peer in result.peers] == ["pi-session-1111"]
    assert wait_for(lambda: broker.events("closed"))
    (register,) = broker.events("register")
    session, requested_id = register[1], register[2]
    assert "name" not in session
    assert session["model"] == OBSERVER_MODEL
    assert session["pid"] == os.getpid()
    assert uuid.UUID(requested_id).version == 4
    # One connection: it registered, listed, said goodbye, and only then hung up.
    assert [entry[0] for entry in broker.log] == ["register", "list", "unregister", "closed"]
    # Nothing of the observer is left behind in the registry.
    assert list(broker.registry) == ["pi-session-1111"]


def test_each_registration_uses_a_fresh_observer_id(broker):
    complete()
    clear_intercom_peer_cache()
    complete()
    first, second = (entry[2] for entry in broker.events("register"))
    assert first != second


def test_frames_split_into_single_bytes_and_interleaved_broadcasts_are_handled(broker):
    broker.add_peer("peer-1", name="alpha")
    broker.drip = True
    broker.sessions_reply = lambda infos, request_id: [
        {"type": "session_joined", "session": {"id": "joiner", "cwd": "/x", "model": "m", "pid": 1}},
        {"type": "presence_update", "session": {"id": "peer-1", "name": "renamed"}},
        {"type": "extension_owner", "namespace": "x"},
        # A late answer to some other request must not be taken for ours.
        {"type": "sessions", "requestId": "someone-else", "sessions": [{"id": "ghost", "cwd": "/", "model": "m", "pid": 2, "name": "ghost"}]},
        {"type": "sessions", "requestId": request_id, "sessions": infos},
    ]
    result = complete()
    assert result.status == "ok"
    assert [peer["id"] for peer in result.peers] == ["peer-1"]


def test_frames_arriving_coalesced_in_one_read_are_handled(broker):
    broker.add_peer("peer-1", name="alpha")
    broker.coalesce = True
    result = complete()
    assert result.status == "ok"
    assert [peer["id"] for peer in result.peers] == ["peer-1"]


def test_every_observer_marked_row_is_dropped_not_only_the_current_one(broker):
    broker.add_peer("real-1", name="alpha")
    # Observers owned by another process or an overlapping request.
    broker.add_peer("other-observer-1", model=OBSERVER_MODEL, status="idle")
    broker.add_peer("other-observer-2", name="named-observer", model=OBSERVER_MODEL)
    result = complete()
    assert result.status == "ok"
    assert [peer["id"] for peer in result.peers] == ["real-1"]


def test_overlapping_live_observers_never_appear_in_each_others_snapshots(broker):
    broker.add_peer("real-1", name="alpha")
    broker.reply_delay = 0.15
    snapshots: list[peers_module._Snapshot] = []
    threads = [threading.Thread(target=lambda: snapshots.append(peers_module._read_snapshot(broker.path))) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)

    # The overlap really happened: some listing carried both observers.
    assert max(sum(1 for info in listing if info["model"] == OBSERVER_MODEL) for listing in broker.listed) == 2
    assert [snapshot.status for snapshot in snapshots] == ["ok", "ok"]
    for snapshot in snapshots:
        assert [row.id for row in snapshot.rows] == ["real-1"]


# ---- Invalid and hostile data ----------------------------------------------


def test_malformed_rows_are_dropped_and_valid_rows_survive(broker):
    broker.add_peer("good-1", name="good", status=None)
    broker.add_peer("blank-name", name="   ")

    def reply(infos, request_id):
        bad = [
            "not-an-object",
            {"cwd": "/x", "model": "m", "pid": 1},                         # no id
            {"id": "  ", "cwd": "/x", "model": "m", "pid": 1},              # blank id
            {"id": "pid-str", "cwd": "/x", "model": "m", "pid": "123"},     # pid not a number
            {"id": "pid-bool", "cwd": "/x", "model": "m", "pid": True},     # bool is not a number on the wire
            {"id": "cwd-null", "cwd": None, "model": "m", "pid": 1},
            {"id": "model-null", "cwd": "/x", "model": None, "pid": 1},
            {"id": "name-num", "cwd": "/x", "model": "m", "pid": 1, "name": 5},
            {"id": "status-num", "cwd": "/x", "model": "m", "pid": 1, "status": 5},
        ]
        return [{"type": "sessions", "requestId": request_id, "sessions": [*bad, *infos]}]

    broker.sessions_reply = reply
    result = complete()
    assert result.status == "ok"
    assert sorted(peer["id"] for peer in result.peers) == ["blank-name", "good-1"]
    good = by_id(result)["good-1"]
    assert good["status"] is None
    blank = by_id(result)["blank-name"]
    assert blank["name"] is None and blank["label"] == UNNAMED_LABEL


def _reply(frames):
    return lambda infos, request_id: [item(infos, request_id) if callable(item) else item for item in frames]


PROTOCOL_VIOLATIONS = {
    "sessions-not-a-list": lambda b: setattr(b, "sessions_reply", lambda infos, rid: [{"type": "sessions", "requestId": rid, "sessions": "nope"}]),
    "observer-row-missing": lambda b: setattr(
        b, "sessions_reply", lambda infos, rid: [{"type": "sessions", "requestId": rid, "sessions": [i for i in infos if i["model"] != OBSERVER_MODEL]}]
    ),
    "no-row-parses": lambda b: setattr(b, "sessions_reply", lambda infos, rid: [{"type": "sessions", "requestId": rid, "sessions": [{"id": 5}, "x"]}]),
    "non-json-frame": lambda b: setattr(b, "registered_reply", lambda sid: [raw_frame(b"not json")]),
    "non-utf8-frame": lambda b: setattr(b, "registered_reply", lambda sid: [raw_frame(b"\xff\xfe\x00")]),
    "json-array-frame": lambda b: setattr(b, "registered_reply", lambda sid: [raw_frame(b"[1,2]")]),
    "untyped-object-frame": lambda b: setattr(b, "registered_reply", lambda sid: [raw_frame(b'{"sessionId":"x"}')]),
    "oversized-length-prefix": lambda b: setattr(b, "registered_reply", lambda sid: [struct.pack(">I", 0xFFFFFFFF)]),
    "error-frame-instead-of-registered": lambda b: setattr(
        b, "registered_reply", lambda sid: [{"type": "error", "error": "Too many registered intercom sessions"}]
    ),
    "registered-without-session-id": lambda b: setattr(b, "registered_reply", lambda sid: [{"type": "registered"}]),
    "error-frame-instead-of-sessions": lambda b: setattr(
        b, "sessions_reply", lambda infos, rid: [{"type": "error", "error": "Intercom broker rate limit exceeded"}]
    ),
    "eof-before-registered": lambda b: setattr(b, "close_after", "register"),
    "eof-before-sessions": lambda b: setattr(b, "close_after", "list"),
}


@pytest.mark.parametrize("case", sorted(PROTOCOL_VIOLATIONS))
def test_a_protocol_violation_is_an_explicit_error_status_with_no_peers(broker, case):
    broker.add_peer("real-1", name="alpha")
    PROTOCOL_VIOLATIONS[case](broker)
    result = complete()
    assert (result.status, result.peers, result.truncated) == ("error", [], False)
    # The observer never outlives a failed exchange.
    assert wait_for(lambda: broker.events("closed"))
    assert list(broker.registry) == ["real-1"]


# ---- Missing broker, deadline, cache ---------------------------------------


def test_missing_or_refusing_sockets_are_unavailable(tmp_path_factory, monkeypatch):
    directory = tmp_path_factory.mktemp("sock", numbered=True)
    stale = directory / "stale.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(stale))
    listener.close()  # the file stays, nothing listens
    regular_file = directory / "file"
    regular_file.write_text("x")

    for path in (directory / "missing.sock", stale, regular_file / "broker.sock"):
        monkeypatch.setenv("CODOXEAR_OAR_INTERCOM_SOCKET", str(path))
        clear_intercom_peer_cache()
        result = complete()
        assert (result.status, result.peers, result.truncated) == ("unavailable", [], False), path


def test_an_overlong_socket_path_is_an_error_not_unavailable(monkeypatch):
    monkeypatch.setenv("CODOXEAR_OAR_INTERCOM_SOCKET", "/tmp/" + "x" * 200 + "/broker.sock")
    assert complete().status == "error"


def test_unavailable_is_never_cached_so_a_late_broker_is_seen_at_once(tmp_path_factory, monkeypatch):
    directory = tmp_path_factory.mktemp("late", numbered=True)
    monkeypatch.setenv("CODOXEAR_OAR_INTERCOM_SOCKET", str(directory / "b.sock"))
    assert complete().status == "unavailable"
    late = FakeBroker(directory)
    try:
        late.add_peer("peer-1", name="alpha")
        result = complete()
        assert result.status == "ok" and [peer["id"] for peer in result.peers] == ["peer-1"]
    finally:
        late.close()


def test_a_silent_broker_times_out_within_the_deadline_and_releases_its_connection(broker, monkeypatch):
    monkeypatch.setattr(peers_module, "BROKER_DEADLINE_SECONDS", 0.25)
    broker.silent = True
    started = time.monotonic()
    result = complete()
    elapsed = time.monotonic() - started
    assert (result.status, result.peers) == ("timeout", [])
    assert 0.2 <= elapsed < 0.6
    # Best-effort unregister reached the broker, and the connection was closed.
    assert wait_for(lambda: broker.events("closed"))
    assert broker.events("unregister")
    assert broker.registry == {}


def test_a_half_delivered_frame_cannot_outlive_the_deadline(broker, monkeypatch):
    monkeypatch.setattr(peers_module, "BROKER_DEADLINE_SECONDS", 0.25)
    broker.registered_reply = lambda sid: [struct.pack(">I", 500)[:2]]
    started = time.monotonic()
    assert complete().status == "timeout"
    assert time.monotonic() - started < 0.6


def test_one_deadline_covers_the_whole_exchange_not_each_read(broker, monkeypatch):
    # Each reply alone (0.2 s) fits the 0.3 s deadline; the two together do not.
    monkeypatch.setattr(peers_module, "BROKER_DEADLINE_SECONDS", 0.3)
    broker.reply_delay = 0.2
    started = time.monotonic()
    result = complete()
    elapsed = time.monotonic() - started
    assert result.status == "timeout"
    assert 0.25 <= elapsed < 0.7
    assert wait_for(lambda: broker.events("closed"))
    assert broker.registry == {}


def test_success_is_reused_briefly_then_refreshed(broker, monkeypatch):
    monkeypatch.setattr(peers_module, "CACHE_OK_SECONDS", 0.3)
    broker.add_peer("peer-1", name="alpha")
    assert [peer["id"] for peer in complete().peers] == ["peer-1"]
    broker.add_peer("peer-2", name="beta")
    # Within the window: one registration serves both calls.
    assert [peer["id"] for peer in complete().peers] == ["peer-1"]
    assert len(broker.events("register")) == 1
    time.sleep(0.35)
    assert sorted(peer["id"] for peer in complete().peers) == ["peer-1", "peer-2"]
    assert len(broker.events("register")) == 2


@pytest.mark.parametrize("failure", ["timeout", "error"])
def test_timeout_and_error_are_remembered_longer_than_a_success(broker, monkeypatch, failure):
    monkeypatch.setattr(peers_module, "BROKER_DEADLINE_SECONDS", 0.2)
    monkeypatch.setattr(peers_module, "CACHE_OK_SECONDS", 0.05)
    monkeypatch.setattr(peers_module, "CACHE_FAILURE_SECONDS", 0.5)
    if failure == "timeout":
        broker.silent = True
    else:
        broker.registered_reply = lambda sid: [raw_frame(b"not json")]
    assert complete().status == failure
    started = time.monotonic()
    again = complete()
    assert again.status == failure
    # The second answer is the remembered one: no new connection, no new wait.
    assert time.monotonic() - started < 0.1
    assert len(broker.events("register")) == 1
    time.sleep(0.55)
    assert complete().status == failure
    assert len(broker.events("register")) == 2


def test_concurrent_requests_share_one_registration(broker):
    broker.add_peer("peer-1", name="alpha")
    broker.reply_delay = 0.1
    results: list[PeerCompletion] = []
    barrier = threading.Barrier(8)

    def run():
        barrier.wait(5)
        results.append(complete())

    threads = [threading.Thread(target=run) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert [result.status for result in results] == ["ok"] * 8
    assert len(broker.events("register")) == 1


def test_socket_path_resolution_order(monkeypatch, tmp_path):
    assert intercom_socket_path({"CODOXEAR_OAR_INTERCOM_SOCKET": " /x/b.sock ", "PI_CODING_AGENT_DIR": "/a"}) == "/x/b.sock"
    assert intercom_socket_path({"PI_CODING_AGENT_DIR": "/a/b"}) == "/a/b/intercom/broker.sock"
    assert intercom_socket_path({"PI_CODING_AGENT_DIR": "rel/agent"}) == os.path.abspath("rel/agent") + "/intercom/broker.sock"
    monkeypatch.setenv("HOME", str(tmp_path))
    assert intercom_socket_path({"CODOXEAR_OAR_INTERCOM_SOCKET": "  ", "PI_CODING_AGENT_DIR": ""}) == str(tmp_path / ".pi/agent/intercom/broker.sock")


# ---- What gets inserted ----------------------------------------------------


def test_a_name_is_inserted_only_when_it_is_unique_and_one_word_otherwise_the_full_id(broker):
    broker.add_peer("11111111-aaaa-4aaa-8aaa-aaaaaaaaaaaa", name="solo")
    broker.add_peer("22222222-bbbb-4bbb-8bbb-bbbbbbbbbbbb", name="Twin")
    broker.add_peer("33333333-cccc-4ccc-8ccc-cccccccccccc", name="twin")
    broker.add_peer("44444444-dddd-4ddd-8ddd-dddddddddddd", name="my session")
    broker.add_peer("55555555-eeee-4eee-8eee-eeeeeeeeeeee", name=None)
    broker.add_peer("66666666-ffff-4fff-8fff-ffffffffffff", name="   ")
    broker.add_peer("77777777-aaaa-4aaa-8aaa-aaaaaaaaaaaa", name="tab\tname")
    peers = by_id(complete())

    assert (peers["11111111-aaaa-4aaa-8aaa-aaaaaaaaaaaa"]["completion"], peers["11111111-aaaa-4aaa-8aaa-aaaaaaaaaaaa"]["completion_kind"]) == ("solo", "name")
    for peer_id in (
        "22222222-bbbb-4bbb-8bbb-bbbbbbbbbbbb",  # case-insensitive duplicate
        "33333333-cccc-4ccc-8ccc-cccccccccccc",
        "44444444-dddd-4ddd-8ddd-dddddddddddd",  # whitespace
        "55555555-eeee-4eee-8eee-eeeeeeeeeeee",  # unnamed
        "66666666-ffff-4fff-8fff-ffffffffffff",  # blank
        "77777777-aaaa-4aaa-8aaa-aaaaaaaaaaaa",  # tab
    ):
        # The whole id, not a prefix: a prefix is only as unique as today's registry.
        assert (peers[peer_id]["completion"], peers[peer_id]["completion_kind"]) == (peer_id, "id")
    assert peers["44444444-dddd-4ddd-8ddd-dddddddddddd"]["label"] == "my session"
    assert peers["55555555-eeee-4eee-8eee-eeeeeeeeeeee"]["label"] == UNNAMED_LABEL


def test_duplicates_are_counted_across_the_whole_snapshot_before_the_query_filter(broker):
    broker.add_peer("aaaa1111-0000", name="twin")
    broker.add_peer("bbbb2222-0000", name="TWIN")
    # Only the first row matches the query (by id), but its name is still ambiguous.
    (peer,) = complete("aaaa1111").peers
    assert (peer["id"], peer["completion"], peer["completion_kind"]) == ("aaaa1111-0000", "aaaa1111-0000", "id")


def test_duplicates_are_counted_before_the_selected_self_is_removed(broker):
    broker.add_peer("self-0000", name="shared")
    broker.add_peer("other-0000", name="Shared")
    (peer,) = complete(session=selected(thread_id="self-0000")).peers
    # `shared` would still resolve to two sessions, one of them this composer's own.
    assert (peer["id"], peer["completion"], peer["completion_kind"]) == ("other-0000", "other-0000", "id")


def test_a_name_equal_to_a_different_peers_id_is_never_inserted(broker):
    # The broker resolves an exact id before it looks at names: `@foo` would go to B.
    broker.add_peer("aaaa1111-0000-4000-8000-000000000000", name="foo")
    broker.add_peer("foo", name=None)
    peers = by_id(complete("foo"))
    a = peers["aaaa1111-0000-4000-8000-000000000000"]
    assert (a["completion"], a["completion_kind"]) == ("aaaa1111-0000-4000-8000-000000000000", "id")
    assert a["completion"] != "foo"
    assert peers["foo"]["completion"] == "foo"


def test_only_an_exact_id_collision_demotes_a_name_and_a_peers_own_id_does_not(broker):
    broker.add_peer("same", name="same")          # the name reaches this very peer
    broker.add_peer("1111-aaaa", name="BAR")      # another peer's id differs only by case
    broker.add_peer("bar", name=None)             # ids are matched exactly, so `BAR` is still safe
    peers = by_id(complete())
    assert (peers["same"]["completion"], peers["same"]["completion_kind"]) == ("same", "name")
    assert (peers["1111-aaaa"]["completion"], peers["1111-aaaa"]["completion_kind"]) == ("BAR", "name")


def test_peers_carry_exactly_the_contract_fields_with_no_origin_inference(broker):
    # Shapes a Pi session and an OAR bridge actually register with.
    broker.add_peer("pi-session-1111", name="alpha", model="claude-opus-4", pid=4001, cwd="/work/a", status="busy")
    broker.add_peer("d55f75dc-101e-41e1-8546-f46688428a41", name="oar-beta", model="claude-code", pid=4002, cwd="/work/oar")
    result = complete()
    assert result.status == "ok"
    for peer in result.peers:
        assert set(peer) == PEER_FIELDS
    peers = by_id(result)
    assert peers["pi-session-1111"] == {
        "id": "pi-session-1111", "short_id": "pi-sessi", "name": "alpha", "label": "alpha", "completion": "alpha",
        "completion_kind": "name", "cwd": "/work/a", "same_cwd": True, "model": "claude-opus-4", "status": "busy",
    }
    assert peers["d55f75dc-101e-41e1-8546-f46688428a41"]["short_id"] == "d55f75dc"
    assert peers["d55f75dc-101e-41e1-8546-f46688428a41"]["same_cwd"] is False


# ---- Self exclusion --------------------------------------------------------


def test_self_is_excluded_by_exact_thread_id(broker):
    broker.add_peer("pi-self", name="me", pid=4001)
    broker.add_peer("pi-other", name="you", pid=4002)
    assert [p["id"] for p in complete(session=selected(thread_id="pi-self")).peers] == ["pi-other"]
    # No thread id on the selected session is "no evidence", never a wildcard.
    assert sorted(p["id"] for p in complete(session=selected(thread_id="")).peers) == ["pi-other", "pi-self"]
    # Names and cwd are not identity.
    assert sorted(p["id"] for p in complete(session=selected(thread_id="me")).peers) == ["pi-other", "pi-self"]


def test_a_pi_pid_excludes_self_when_exactly_one_peer_has_it(broker):
    broker.add_peer("pi-self", name="me", pid=4001)
    broker.add_peer("pi-other", name="you", pid=4002)
    assert [p["id"] for p in complete(session=selected(codex_pid=4001)).peers] == ["pi-other"]
    # The pid rule belongs to Pi sessions and to a real pid only.
    assert len(complete(session=selected(codex_pid=4001, agent_backend="oar")).peers) == 2
    assert len(complete(session=selected(codex_pid=0)).peers) == 2


def test_siblings_sharing_a_pi_pid_are_never_hidden_by_the_pid(broker):
    # Several SDK sessions can live in one process: the pid cannot say which is ours.
    broker.add_peer("sdk-1", name="one", pid=4001)
    broker.add_peer("sdk-2", name="two", pid=4001)
    broker.add_peer("pi-other", name="you", pid=4002)
    # Without an exact session id nothing is excluded ...
    assert sorted(p["id"] for p in complete(session=selected(codex_pid=4001)).peers) == ["pi-other", "sdk-1", "sdk-2"]
    # ... and with one, exactly that session is, and its sibling stays.
    assert sorted(p["id"] for p in complete(session=selected(codex_pid=4001, thread_id="sdk-2")).peers) == ["pi-other", "sdk-1"]


def test_the_pid_count_ignores_observers_so_a_lone_pi_peer_is_still_excluded(broker):
    broker.add_peer("pi-self", name="me", pid=os.getpid())  # same pid as the observer's process
    broker.add_peer("other-observer", model=OBSERVER_MODEL, pid=os.getpid())
    assert complete(session=selected(codex_pid=os.getpid())).peers == []


def test_a_pi_subagent_child_is_a_peer_not_self(broker):
    # The child is a descendant of the Pi process, not the Pi process.
    broker.add_peer("child-1", name="subagent-chat-abcd1234", pid=os.getpid())
    assert [p["id"] for p in complete(session=selected(codex_pid=os.getppid())).peers] == ["child-1"]


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="parent pid comes from /proc")
def test_an_oar_bridge_is_self_only_as_a_direct_child_of_the_selected_host(broker):
    broker.add_peer("oar-bridge-1", name="me", pid=os.getpid())
    broker.add_peer("oar-other", name="you", pid=999_999_999)
    parent = os.getppid()
    grandparent = int(Path(f"/proc/{parent}/stat").read_text().rsplit(") ", 1)[1].split()[1])

    assert [p["id"] for p in complete(session=selected(agent_backend="oar", broker_pid=parent)).peers] == ["oar-other"]
    # Only the direct parent: an ancestor further up is not the bridge's host.
    assert len(complete(session=selected(agent_backend="oar", broker_pid=grandparent)).peers) == 2
    assert len(complete(session=selected(agent_backend="oar", broker_pid=0)).peers) == 2
    # The rule is OAR's: it does not apply to a Pi session.
    assert len(complete(session=selected(agent_backend="pi", broker_pid=parent)).peers) == 2


# ---- Ranking, filtering, cap -----------------------------------------------


def test_names_rank_exact_then_substring_then_fuzzy(broker):
    broker.add_peer("id-1", name="my-alpha")
    broker.add_peer("id-2", name="a-l-p-h-a")
    broker.add_peer("id-4", name="alphabet")
    broker.add_peer("id-5", name="alpha")
    broker.add_peer("id-6", name="beta")
    assert [p["name"] for p in complete("alpha").peers] == ["alpha", "alphabet", "my-alpha", "a-l-p-h-a"]
    # Same result for padding and case.
    assert [p["name"] for p in complete("  ALPHA ").peers] == ["alpha", "alphabet", "my-alpha", "a-l-p-h-a"]


UUID_AB = "ab12cd34-5678-4abc-8def-0123456789ab"


def test_an_id_prefix_matches_only_from_eight_characters_and_never_by_chance(broker):
    assert ID_PREFIX_MIN_CHARS == 8
    # Names without any query letter, so only the id could possibly match.
    broker.add_peer(UUID_AB, name="mix")
    broker.add_peer("cd56ef78-0000-4000-8000-000000000000", name="mop")
    for query in ("a", "ab", "ab12", "ab12cd3"):
        assert complete(query).peers == [], query
    assert [p["id"] for p in complete("ab12cd34").peers] == [UUID_AB]
    assert [p["id"] for p in complete(" AB12CD34-5678 ").peers] == [UUID_AB]
    # A prefix is a prefix: a later slice of the id is not, and neither is an
    # eight-character subsequence of it (a, 1, c, d, 3, 4, 5, 6 all occur in order).
    assert complete("b12cd345").peers == []
    subsequence = "a1cd3456"
    assert not UUID_AB.startswith(subsequence) and file_search_score(UUID_AB, subsequence) >= 0
    assert complete(subsequence).peers == []


def test_one_letter_queries_do_not_pull_in_uuid_only_peers(broker):
    for digit in "0123456789abcdef":
        broker.add_peer(f"{digit}1111111-2222-4333-8444-555555555555", name=f"mix-{ord(digit)}")
    for letter in "abcdef":
        assert complete(letter).peers == [], letter


def test_an_exact_full_id_finds_its_peer_at_any_length_and_ranks_before_names(broker):
    broker.add_peer("foo", name=None)
    broker.add_peer(UUID_AB, name="mix")
    broker.add_peer("11111111-aaaa-4aaa-8aaa-aaaaaaaaaaaa", name="foo")
    # The broker resolves an exact id before any name, so the id's peer is listed first.
    assert [p["id"] for p in complete("foo").peers] == ["foo", "11111111-aaaa-4aaa-8aaa-aaaaaaaaaaaa"]
    # Case does not hide an id from a menu (a short id has no prefix rule to fall back on).
    assert [p["id"] for p in complete("FOO").peers] == ["foo", "11111111-aaaa-4aaa-8aaa-aaaaaaaaaaaa"]
    assert [p["id"] for p in complete(UUID_AB.upper()).peers] == [UUID_AB]


def test_any_real_name_match_outranks_an_id_prefix_match_however_weak(broker):
    query = "ab12cd34"
    weak = "a_____b_____1_____2_____c_____d_____3_____4"
    # A genuine but poor fuzzy match: the kind a fixed id score used to outrank.
    assert 0 <= file_search_score(weak, query) < 100
    broker.add_peer(UUID_AB, name="mix")
    broker.add_peer("99999999-0000-4000-8000-000000000000", name=weak)
    assert [p["id"] for p in complete(query).peers] == ["99999999-0000-4000-8000-000000000000", UUID_AB]


def test_the_whole_stripped_query_matches_including_a_slash(broker):
    broker.add_peer("id-1", name="team/alpha")
    broker.add_peer("id-2", name="alpha")
    assert [p["id"] for p in complete("team/al").peers] == ["id-1"]
    assert [p["id"] for p in complete(" /alpha ").peers] == ["id-1"]
    assert complete("team/zz").peers == []


def test_ties_break_deterministically_by_name_then_raw_name_then_id(broker):
    for peer_id, name in (("id-9", "same"), ("id-1", "same"), ("id-5", "Same"), ("id-7", None), ("id-3", None)):
        broker.add_peer(peer_id, name=name)
    expected = ["id-5", "id-1", "id-9", "id-3", "id-7"]  # Same < same, then unnamed by id
    assert [p["id"] for p in complete().peers] == expected
    clear_intercom_peer_cache()
    assert [p["id"] for p in complete().peers] == expected


def test_an_empty_query_lists_same_cwd_peers_first_then_by_name(broker):
    broker.add_peer("id-1", name="zulu", cwd="/work/a")
    broker.add_peer("id-2", name="alpha", cwd="/elsewhere")
    broker.add_peer("id-3", name="mike", cwd="/work/a/")      # lexically the same directory
    broker.add_peer("id-4", name="bravo", cwd="/work/a/../b")
    expected = ["mike", "zulu", "alpha", "bravo"]
    assert [p["name"] for p in complete().peers] == expected
    assert [p["name"] for p in complete("   ").peers] == expected
    assert [p["same_cwd"] for p in complete().peers] == [True, True, False, False]


def test_peers_are_capped_separately_after_ordering_and_report_truncation(broker):
    for index in range(25):
        # The first five are in another directory, so they order after the cap line.
        broker.add_peer(f"id-{index:02d}", name=f"p{index:02d}", cwd="/elsewhere" if index < 5 else SESSION_CWD)
    result = complete()
    assert PEERS_LIMIT == 20
    assert [p["name"] for p in result.peers] == [f"p{index:02d}" for index in range(5, 25)]
    assert result.truncated is True

    broker_exact = complete("p0", limit=3)
    assert len(broker_exact.peers) == 3 and broker_exact.truncated is True
    assert complete("p24").truncated is False


# ---- Submit / collect ------------------------------------------------------


def test_collect_bounds_the_wait_from_submission_and_maps_failures_to_statuses(monkeypatch):
    monkeypatch.setattr(peers_module, "RESULT_WAIT_SECONDS", 0.2)
    release = threading.Event()

    def blocked(session, *, query):
        release.wait(5)
        return PeerCompletion(peers=[], status="ok", truncated=False)

    def raising(session, *, query):
        raise RuntimeError("boom")

    try:
        monkeypatch.setattr(peers_module, "complete_intercom_peers", blocked)
        request = submit_intercom_peers(selected(), query="")
        time.sleep(0.3)  # other work (the file listing) outlived the peer deadline
        started = time.monotonic()
        assert collect_intercom_peers(request) == PeerCompletion(peers=[], status="timeout", truncated=False)
        assert time.monotonic() - started < 0.1

        monkeypatch.setattr(peers_module, "complete_intercom_peers", raising)
        assert collect_intercom_peers(submit_intercom_peers(selected(), query="")).status == "error"

        # An answer that landed after the deadline but before collection is kept.
        monkeypatch.setattr(peers_module, "complete_intercom_peers", lambda session, *, query: PeerCompletion([{"id": "x"}], "ok", False))
        late = submit_intercom_peers(selected(), query="")
        time.sleep(0.3)
        assert collect_intercom_peers(late).peers == [{"id": "x"}]
    finally:
        release.set()


# ---- Through the route with a real socket ----------------------------------


class _Handler:
    def _unauthorized(self) -> None:
        raise AssertionError("unauthorized")


class _Manager:
    def __init__(self, session) -> None:
        self.session = session

    def refresh_session_meta(self, session_id: str) -> None:
        pass

    def get_session(self, session_id: str):
        return self.session


def _unused(*_args, **_kwargs):
    raise AssertionError("unexpected dependency call")


def _route(session, query: str, responses: list, **overrides) -> None:
    values: dict[str, Any] = dict(
        require_auth=lambda _handler: True,
        json_response=lambda _handler, status, payload: responses.append((status, payload)),
        resolve_session_cwd=lambda raw: Path(raw).resolve(),
        resolve_existing_session_file=_unused, resolve_session_path=_unused, resolve_git_client_file_view=_unused,
        resolve_git_existing_regular_file=_unused, resolve_existing_absolute_file=_unused, read_client_file_view=_unused,
        read_regular_file_prefix=_unused, search_session_relative_files=_unused, list_session_relative_files=_unused,
        list_session_relative_file_entries=_unused, file_kind=_unused, ensure_media_preview=_unused,
        ensure_office_preview=_unused, inspect_downloadable_file=_unused, download_disposition=_unused,
        send_inline_file_response=_unused, send_attachment_file_response=_unused, file_search_limit=120,
    )
    values.update(overrides)
    handle_file_get_route(
        _Handler(), path="/api/sessions/s/file/complete", query=query, manager=_Manager(session),
        deps=FileGetRouteDeps(**values), match_session_route=lambda path, *parts: "s" if path == "/api/sessions/s/" + "/".join(parts) else None,
    )


def test_route_without_mention_returns_the_unchanged_payload_and_never_contacts_the_broker(broker, tmp_path):
    (tmp_path / "alpha.txt").write_text("a")
    broker.add_peer("peer-1", name="alpha")
    responses: list = []
    _route(selected(cwd=str(tmp_path)), "path=al", responses)
    assert responses == [
        (200, {"ok": True, "dir": str(tmp_path.resolve()), "entries": [{"name": "alpha.txt", "completion": "alpha.txt", "is_dir": False}], "truncated": False})
    ]
    assert broker.log == []


def test_route_with_mention_adds_live_peers_next_to_unchanged_file_entries(broker, tmp_path):
    (tmp_path / "alpha.txt").write_text("a")
    broker.add_peer("peer-1", name="alpha-agent", cwd=str(tmp_path))
    broker.add_peer("peer-2", name="unrelated")
    responses: list = []
    _route(selected(cwd=str(tmp_path)), "path=al&mention=1", responses)
    (status, payload), = responses
    assert status == 200
    assert payload["entries"] == [{"name": "alpha.txt", "completion": "alpha.txt", "is_dir": False}]
    assert payload["peers_status"] == "ok" and payload["peers_truncated"] is False
    assert payload["peers"] == [
        {"id": "peer-1", "short_id": "peer-1", "name": "alpha-agent", "label": "alpha-agent", "completion": "alpha-agent",
         "completion_kind": "name", "cwd": str(tmp_path), "same_cwd": True, "model": "claude-opus-4", "status": "idle"}
    ]


def test_route_returns_files_with_a_timeout_status_when_the_broker_never_answers(broker, tmp_path, monkeypatch):
    monkeypatch.setattr(peers_module, "BROKER_DEADLINE_SECONDS", 0.3)
    (tmp_path / "alpha.txt").write_text("a")
    broker.silent = True
    responses: list = []
    started = time.monotonic()
    _route(selected(cwd=str(tmp_path)), "path=al&mention=1", responses)
    elapsed = time.monotonic() - started
    (status, payload), = responses
    assert status == 200
    assert [entry["name"] for entry in payload["entries"]] == ["alpha.txt"]
    assert (payload["peers"], payload["peers_status"], payload["peers_truncated"]) == ([], "timeout", False)
    assert elapsed < 0.9


def test_route_returns_files_with_an_unavailable_status_when_there_is_no_broker(tmp_path):
    (tmp_path / "alpha.txt").write_text("a")
    responses: list = []
    _route(selected(cwd=str(tmp_path)), "path=al&mention=1", responses)
    (status, payload), = responses
    assert status == 200
    assert [entry["name"] for entry in payload["entries"]] == ["alpha.txt"]
    assert (payload["peers"], payload["peers_status"]) == ([], "unavailable")
