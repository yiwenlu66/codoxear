"""Live pi-intercom peers for the composer's `@` mention completion.

The broker has no read-only listing: every operation except `health` requires a
registered connection, and `list` returns the whole registry, requester
included. A listing is therefore a transient registration — connect, register a
fresh unnamed observer, `list`, `unregister`, close — that peers see as one
`session_joined`/`session_left` pair (measured at about a millisecond).

Contract choices that follow from that mechanism:

* **Connect-only.** The server never spawns the broker; a missing or refusing
  socket is simply "unavailable".
* **Fresh id, no name, marked model.** `register` with an existing `sessionId`
  evicts that peer, and a named observer could make a real name ambiguous while
  it is connected, so the observer id is a new UUID and carries no name. The id
  the broker echoes in `registered` is authoritative. Every observer carries
  `OBSERVER_MODEL`, and a snapshot drops every row bearing it — not just this
  observer's own — because observers in other processes (a second server, an
  overlapping request) are visible to each other and are not targets.
* **One monotonic deadline** covers connect, every read and every write. A
  stopped broker accepts the connection and then never answers, so no
  per-operation timeout would bound the whole exchange.
* **Duplicates are counted over the whole snapshot** before the query or self
  filter touches it, because a send resolves a name against every registered
  session, including ones this listing hides.
* **No origin inference.** Pi and OAR peers are the same wire object; nothing
  here classifies a peer by its model, name or pid.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
import errno
import json
import os
from pathlib import Path
import socket
import struct
import threading
import time
from typing import Any, TypeGuard
import uuid

from .file_search import file_search_score


PEERS_LIMIT = 20
BROKER_DEADLINE_SECONDS = 0.5
# Outer bound, measured from submission: queueing plus the broker exchange.
RESULT_WAIT_SECONDS = 0.75
CACHE_OK_SECONDS = 1.5
CACHE_FAILURE_SECONDS = 5.0
MAX_FRAME_BYTES = 1024 * 1024
# An id prefix is a deliberate lookup only once it is as long as the short id a
# peer list prints. Ids are random hex, so a shorter prefix is chance: one
# character matches about one peer in sixteen. An exact full id works at any length.
ID_PREFIX_MIN_CHARS = 8
UNNAMED_LABEL = "Unnamed session"
# The internal marker every transient observer registers under. Real peers report
# a live model id (or an OAR runtime id) and never this.
OBSERVER_MODEL = "codoxear-completion"

STATUS_OK = "ok"
STATUS_UNAVAILABLE = "unavailable"
STATUS_TIMEOUT = "timeout"
STATUS_ERROR = "error"

# Errors that mean "there is no broker here", as opposed to a broker that
# misbehaved or a socket we may not use.
_UNAVAILABLE_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ECONNREFUSED})
_CACHE_TTL_BY_STATUS = {STATUS_OK: "ok", STATUS_TIMEOUT: "failure", STATUS_ERROR: "failure"}
_UNREGISTER_GRACE_SECONDS = 0.05

_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="intercom-peers")


@dataclass(frozen=True)
class PeerCompletion:
    peers: list[dict[str, Any]]
    status: str
    truncated: bool


@dataclass(frozen=True)
class PeerRequest:
    """An in-flight peer lookup and the instant it must have answered by."""

    future: Future
    deadline: float


@dataclass(frozen=True)
class _Row:
    id: str
    name: str | None
    cwd: str
    model: str
    status: str | None
    pid: int | float


@dataclass(frozen=True)
class _Snapshot:
    status: str
    rows: tuple[_Row, ...] = ()


class _PeerFailure(Exception):
    def __init__(self, status: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status


def intercom_socket_path(env: Any = None) -> str:
    """The broker endpoint, resolved exactly as pi-intercom and the OAR bridge do.

    `CODOXEAR_OAR_INTERCOM_SOCKET` (the bridge's explicit override) wins, then
    `$PI_CODING_AGENT_DIR/intercom/broker.sock`, then `~/.pi/agent/...`.
    """
    env = os.environ if env is None else env
    override = str(env.get("CODOXEAR_OAR_INTERCOM_SOCKET") or "").strip()
    if override:
        return override
    agent_dir = str(env.get("PI_CODING_AGENT_DIR") or "").strip()
    base = Path(os.path.abspath(agent_dir)) if agent_dir else Path.home() / ".pi" / "agent"
    return str(base / "intercom" / "broker.sock")


# ---- Wire protocol ---------------------------------------------------------


def _remaining(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise _PeerFailure(STATUS_TIMEOUT, "intercom broker deadline exceeded")
    return left


class _Connection:
    """Length-prefixed JSON frames over one socket under one deadline."""

    def __init__(self, sock: socket.socket, deadline: float) -> None:
        self._sock = sock
        self._deadline = deadline
        self._buffer = bytearray()

    def send(self, message: dict[str, Any]) -> None:
        payload = json.dumps(message, ensure_ascii=False).encode("utf-8")
        self._sock.settimeout(_remaining(self._deadline))
        self._sock.sendall(struct.pack(">I", len(payload)) + payload)

    def receive(self) -> dict[str, Any]:
        while True:
            if len(self._buffer) >= 4:
                (length,) = struct.unpack(">I", bytes(self._buffer[:4]))
                if length > MAX_FRAME_BYTES:
                    raise _PeerFailure(STATUS_ERROR, f"intercom frame of {length} bytes exceeds {MAX_FRAME_BYTES}")
                if len(self._buffer) >= 4 + length:
                    body = bytes(self._buffer[4 : 4 + length])
                    del self._buffer[: 4 + length]
                    try:
                        message = json.loads(body.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError) as exc:
                        raise _PeerFailure(STATUS_ERROR, f"intercom frame is not JSON: {exc}") from exc
                    if not isinstance(message, dict) or not isinstance(message.get("type"), str):
                        raise _PeerFailure(STATUS_ERROR, "intercom frame is not a typed object")
                    return message
            self._sock.settimeout(_remaining(self._deadline))
            chunk = self._sock.recv(65536)
            if not chunk:
                raise _PeerFailure(STATUS_ERROR, "intercom broker closed the connection")
            self._buffer += chunk

    def receive_until(self, message_type: str, *, request_id: str | None = None) -> dict[str, Any]:
        """Return the next `message_type` frame, skipping broadcast traffic.

        A registered observer is sent every peer's `session_joined`,
        `session_left` and `presence_update`; those can arrive between our own
        request and its answer and are not part of the exchange.
        """
        while True:
            message = self.receive()
            kind = message["type"]
            if kind == "error":
                raise _PeerFailure(STATUS_ERROR, f"intercom broker error: {message.get('error')}")
            if kind != message_type:
                continue
            if request_id is not None and message.get("requestId") != request_id:
                continue
            return message


def _is_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_row(entry: object) -> _Row | None:
    """Mirror pi-intercom's `isSessionInfo` for the fields this listing uses."""
    if not isinstance(entry, dict):
        return None
    session_id, cwd, model, pid = entry.get("id"), entry.get("cwd"), entry.get("model"), entry.get("pid")
    if not (isinstance(session_id, str) and session_id.strip() and isinstance(cwd, str) and isinstance(model, str) and _is_number(pid)):
        return None
    name, status = entry.get("name"), entry.get("status")
    if name is not None and not isinstance(name, str):
        return None
    if status is not None and not isinstance(status, str):
        return None
    return _Row(id=session_id, name=name if name and name.strip() else None, cwd=cwd, model=model, status=status, pid=pid)


def _snapshot_from_reply(reply: dict[str, Any], observer_id: str) -> _Snapshot:
    sessions = reply.get("sessions")
    if not isinstance(sessions, list):
        raise _PeerFailure(STATUS_ERROR, "intercom `sessions` reply is not a list")
    rows = [row for row in (_parse_row(entry) for entry in sessions) if row is not None]
    # The broker registers the observer before it answers `list`, so its own row
    # must be there. Its absence means the reply does not mean what we think it
    # does (protocol drift, or every row failed validation) — an error, not an
    # empty peer list.
    if not any(row.id == observer_id for row in rows):
        raise _PeerFailure(STATUS_ERROR, "intercom listing does not contain the observer session")
    return _Snapshot(STATUS_OK, tuple(row for row in rows if row.id != observer_id and row.model != OBSERVER_MODEL))


def _read_snapshot(path: str) -> _Snapshot:
    """One transient registration. Never raises; the status carries the failure."""
    deadline = time.monotonic() + BROKER_DEADLINE_SECONDS
    sock: socket.socket | None = None
    connection: _Connection | None = None
    register_sent = False
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(_remaining(deadline))
        sock.connect(path)
        connection = _Connection(sock, deadline)
        now_ms = int(time.time() * 1000)
        connection.send(
            {
                "type": "register",
                "sessionId": str(uuid.uuid4()),
                "session": {
                    "cwd": os.getcwd(),
                    "model": OBSERVER_MODEL,
                    "pid": os.getpid(),
                    "startedAt": now_ms,
                    "lastActivity": now_ms,
                    "status": "idle",
                },
            }
        )
        register_sent = True
        observer_id = connection.receive_until("registered").get("sessionId")
        if not isinstance(observer_id, str) or not observer_id.strip():
            raise _PeerFailure(STATUS_ERROR, "intercom `registered` reply has no session id")
        request_id = str(uuid.uuid4())
        connection.send({"type": "list", "requestId": request_id})
        return _snapshot_from_reply(connection.receive_until("sessions", request_id=request_id), observer_id)
    except _PeerFailure as exc:
        return _Snapshot(exc.status)
    except TimeoutError:
        return _Snapshot(STATUS_TIMEOUT)
    except OSError as exc:
        return _Snapshot(STATUS_UNAVAILABLE if exc.errno in _UNAVAILABLE_ERRNOS else STATUS_ERROR)
    except Exception:
        return _Snapshot(STATUS_ERROR)
    finally:
        if sock is not None:
            if register_sent and connection is not None:
                # Best effort and tightly bounded: the broker drops the session on
                # EOF as well, so this only shortens the observer's visible life.
                try:
                    sock.settimeout(_UNREGISTER_GRACE_SECONDS)
                    sock.sendall(_frame({"type": "unregister"}))
                except (OSError, ValueError):
                    pass
            sock.close()


def _frame(message: dict[str, Any]) -> bytes:
    payload = json.dumps(message).encode("utf-8")
    return struct.pack(">I", len(payload)) + payload


# ---- Snapshot cache with single flight ------------------------------------


@dataclass
class _Flight:
    done: threading.Event = field(default_factory=threading.Event)
    snapshot: _Snapshot | None = None


_LOCK = threading.Lock()
_CACHE: dict[str, tuple[float, _Snapshot]] = {}
_INFLIGHT: dict[str, _Flight] = {}


def clear_intercom_peer_cache() -> None:
    with _LOCK:
        _CACHE.clear()


def _snapshot(path: str) -> _Snapshot:
    """The registry snapshot, shared across a typing burst or several tabs.

    Successes are reused for a moment and a timeout/error for longer, so a hung
    broker costs one deadline per window rather than one per keystroke.
    `unavailable` (no socket, connection refused) is free to rediscover and is
    never cached, so a broker that starts a second later is seen immediately.
    """
    with _LOCK:
        cached = _CACHE.get(path)
        if cached is not None and time.monotonic() < cached[0]:
            return cached[1]
        flight = _INFLIGHT.get(path)
        owner = flight is None
        if flight is None:
            flight = _Flight()
            _INFLIGHT[path] = flight
    if not owner:
        if not flight.done.wait(RESULT_WAIT_SECONDS) or flight.snapshot is None:
            return _Snapshot(STATUS_TIMEOUT)
        return flight.snapshot
    snapshot = _Snapshot(STATUS_ERROR)
    try:
        snapshot = _read_snapshot(path)
    finally:
        ttl_kind = _CACHE_TTL_BY_STATUS.get(snapshot.status)
        ttl = CACHE_OK_SECONDS if ttl_kind == "ok" else CACHE_FAILURE_SECONDS if ttl_kind == "failure" else 0.0
        with _LOCK:
            if ttl > 0:
                _CACHE[path] = (time.monotonic() + ttl, snapshot)
            else:
                _CACHE.pop(path, None)
            flight.snapshot = snapshot
            if _INFLIGHT.get(path) is flight:
                del _INFLIGHT[path]
            flight.done.set()
    return snapshot


# ---- Presentation ----------------------------------------------------------


def _parent_pid(pid: int | float) -> int | None:
    """Parent of `pid` from /proc (Linux); None where it cannot be determined."""
    if not _is_number(pid) or pid != int(pid) or pid <= 0:
        return None
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(") ", 1)[1].split()
        return int(fields[1])
    except (OSError, IndexError, ValueError):
        return None


def _is_selected_self(row: _Row, session: Any, pid_counts: Counter[int | float]) -> bool:
    """Is this peer the session the composer belongs to?

    Exact identities only. Pi registers `process.pid` and (unless a stable id is
    configured) the Pi session id; the OAR bridge is a direct child of the host
    whose pid is the sidecar's `broker_pid`. No descendant matching: a Pi
    subagent child is a descendant of the Pi process and is a legitimate peer.

    A Pi pid names one peer only when exactly one real peer in the snapshot has
    it: several SDK sessions can share one process, and the pid then cannot say
    which of them is this composer's. Those fall back to the exact session id,
    so a self registered under a custom stable id may stay listed — a visible
    self is recoverable, a hidden sibling is not.
    """
    thread_id = getattr(session, "thread_id", None)
    if isinstance(thread_id, str) and thread_id and row.id == thread_id:
        return True
    backend = getattr(session, "agent_backend", None)
    if backend == "pi":
        pid = getattr(session, "codex_pid", 0)
        return isinstance(pid, int) and pid > 0 and row.pid == pid and pid_counts[pid] == 1
    if backend == "oar":
        host = getattr(session, "broker_pid", 0)
        return isinstance(host, int) and host > 0 and _parent_pid(row.pid) == host
    return False


def _same_cwd(peer_cwd: str, session_cwd: object) -> bool:
    # Lexical on purpose: resolving would stat the filesystem, and this runs on a
    # request that must not stall on an unreachable mount. It only orders rows.
    if not isinstance(session_cwd, str) or not session_cwd or not peer_cwd:
        return False
    return os.path.normpath(peer_cwd) == os.path.normpath(session_cwd)


# Match classes, best first. Ordering is by class, then by name score within the
# name class, never by comparing an id score against a name score: any real name
# match outranks an id-prefix-only match however weak the fuzzy score is.
_RANK_EXACT_ID, _RANK_NAME, _RANK_ID_PREFIX = 0, 1, 2


def _match_rank(row: _Row, query: str) -> tuple[int, int] | None:
    """`(class, -name score)` for a matching peer, None for one that does not match.

    An empty query matches everything and ranks nothing (the caller orders by
    working directory instead).
    """
    if not query:
        return (_RANK_NAME, 0)
    folded = query.casefold()
    if row.id.casefold() == folded:
        return (_RANK_EXACT_ID, 0)
    if row.name is not None:
        score = file_search_score(row.name, query)
        if score >= 0:
            return (_RANK_NAME, -score)
    if len(query) >= ID_PREFIX_MIN_CHARS and row.id.casefold().startswith(folded):
        return (_RANK_ID_PREFIX, 0)
    return None


def _completion(row: _Row, name_counts: Counter[str], ids: frozenset[str]) -> tuple[str, str]:
    """What to insert: the name when it addresses exactly this peer, else its id.

    The broker resolves exact id first, then every case-insensitive name match,
    and refuses an ambiguous name. A name is therefore safe only if it is the
    sole such name in the whole registry, is not a *different* session's id (that
    session would win the exact-id step and the message would go to it), and
    survives as one word in prose (a name with whitespace is ambiguous once the
    menu closes). A name equal to this peer's own id still reaches this peer. The
    fallback is the full id: a short prefix is only as unique as the registry
    happens to be when the message is read.
    """
    name = row.name
    if (
        name is not None
        and not any(char.isspace() for char in name)
        and name_counts[name.casefold()] == 1
        and (name == row.id or name not in ids)
    ):
        return name, "name"
    return row.id, "id"


def _present(rows: tuple[_Row, ...], session: Any, query: str, limit: int) -> PeerCompletion:
    name_counts: Counter[str] = Counter(row.name.casefold() for row in rows if row.name is not None)
    ids = frozenset(row.id for row in rows)
    pid_counts: Counter[int | float] = Counter(row.pid for row in rows)
    session_cwd = getattr(session, "cwd", None)
    matches: list[tuple[_Row, tuple[int, int], bool]] = []
    for row in rows:
        rank = _match_rank(row, query)
        if rank is None or _is_selected_self(row, session, pid_counts):
            continue
        matches.append((row, rank, _same_cwd(row.cwd, session_cwd)))

    def order(match: tuple[_Row, tuple[int, int], bool]) -> tuple:
        row, rank, same_cwd = match
        name = row.name or ""
        by_name = (row.name is None, name.casefold(), name, row.id)
        return (*rank, *by_name) if query else (not same_cwd, *by_name)

    matches.sort(key=order)
    shown = matches[: max(1, int(limit))]
    peers = []
    for row, _score, same_cwd in shown:
        completion, kind = _completion(row, name_counts, ids)
        peers.append(
            {
                "id": row.id,
                "short_id": row.id[:8],
                "name": row.name,
                "label": row.name or UNNAMED_LABEL,
                "completion": completion,
                "completion_kind": kind,
                "cwd": row.cwd,
                "same_cwd": same_cwd,
                "model": row.model,
                "status": row.status,
            }
        )
    return PeerCompletion(peers=peers, status=STATUS_OK, truncated=len(matches) > len(shown))


def complete_intercom_peers(session: Any, *, query: str, limit: int = PEERS_LIMIT) -> PeerCompletion:
    """Peers matching the composer's mention `query`, for the selected `session`.

    `query` is the whole mention after the `@`, stripped, slash included. A
    broker failure is a status, never an exception.
    """
    snapshot = _snapshot(intercom_socket_path())
    if snapshot.status != STATUS_OK:
        return PeerCompletion(peers=[], status=snapshot.status, truncated=False)
    return _present(snapshot.rows, session, str(query).strip(), limit)


def submit_intercom_peers(session: Any, *, query: str) -> PeerRequest:
    """Start the lookup on its own worker so it overlaps the file listing."""
    deadline = time.monotonic() + RESULT_WAIT_SECONDS
    return PeerRequest(future=_EXECUTOR.submit(complete_intercom_peers, session, query=query), deadline=deadline)


def collect_intercom_peers(request: PeerRequest) -> PeerCompletion:
    """The lookup's answer, bounded from submission. Never raises."""
    try:
        return request.future.result(timeout=max(0.0, request.deadline - time.monotonic()))
    except FutureTimeoutError:
        request.future.cancel()
        return PeerCompletion(peers=[], status=STATUS_TIMEOUT, truncated=False)
    except Exception:
        return PeerCompletion(peers=[], status=STATUS_ERROR, truncated=False)
