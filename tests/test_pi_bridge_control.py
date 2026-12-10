from __future__ import annotations

import socket
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from codoxear import sessiond as sessiond_module
from codoxear.pi_bridge_control import bridge_socket_path
from codoxear.pi_bridge_control import pi_session_name_control_reply
from codoxear.pi_bridge_control import set_bridge_session_name
from codoxear.sessiond import Sessiond


def test_an_unanswered_bridge_is_unsettled_and_never_raises(tmp_path: Path) -> None:
    """A bridge that accepts but never replies must come back as data.

    The whole residual this guards: the write helper used to raise, so each
    caller had to remember to translate a timeout into ``pending`` -- and one did
    not. A transport failure is now a return value nobody can forget.
    """
    marker = tmp_path / "active.json"
    sock_path = bridge_socket_path(marker)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(sock_path))
    listener.listen(1)  # accept the connection into the backlog, never answer it
    try:
        reply = set_bridge_session_name(marker, "Alpha", timeout_s=0.2)
    finally:
        listener.close()

    assert reply.get("ok") is False
    assert reply.get("unsettled") is True
    assert "timed out" in str(reply.get("error"))


def test_no_bridge_socket_is_also_unsettled(tmp_path: Path) -> None:
    reply = set_bridge_session_name(tmp_path / "missing.json", "Alpha", timeout_s=0.2)
    assert reply.get("ok") is False
    assert reply.get("unsettled") is True


def test_control_reply_maps_an_unsettled_attempt_to_pending() -> None:
    result = pi_session_name_control_reply(
        {"ok": False, "unsettled": True, "error": "TimeoutError: timed out"},
        name="Alpha",
        thread_id="thread-1",
    )
    assert result == {
        "pending": True,
        "backend": "pi",
        "reason": "pending",
        "detail": "TimeoutError: timed out",
        "thread_id": "thread-1",
    }


def test_control_reply_maps_a_refusal_to_transport() -> None:
    result = pi_session_name_control_reply(
        {"ok": False, "error": "bridge pid mismatch"},
        name="Alpha",
        thread_id="thread-1",
    )
    assert result == {"ok": False, "backend": "pi", "reason": "transport", "detail": "bridge pid mismatch"}


def test_control_reply_maps_a_success_to_applied() -> None:
    result = pi_session_name_control_reply({"ok": True, "name": "Alpha"}, name="Alpha", thread_id="thread-1")
    assert result == {"ok": True, "backend": "pi", "name": "Alpha", "thread_id": "thread-1"}


def _sessiond_state() -> SimpleNamespace:
    return SimpleNamespace(
        session_id="sid-1",
        session_name_control=True,
        pty_master_fd=9,
        codex_pid=123,
        busy=False,
        turn_open=False,
        pending_calls=0,
        backend_ready_ts=1.0,
        backend_session_name="",
    )


def _sessiond_self(state: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(
        _lock=threading.Lock(),
        state=state,
        pi_active_session_marker_path=Path("/tmp/active.json"),
        _write_meta=lambda: None,
    )


def test_sessiond_reports_an_unsettled_pi_bridge_as_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    """sessiond parity: the same normalizer, so the same ``pending`` outcome."""
    state = _sessiond_state()
    fake_self = _sessiond_self(state)
    monkeypatch.setattr(sessiond_module, "AGENT_BACKEND", "pi")
    monkeypatch.setattr(
        sessiond_module,
        "set_bridge_session_name",
        lambda *_a, **_k: {"ok": False, "unsettled": True, "error": "TimeoutError: timed out"},
    )

    result = Sessiond._set_session_name(fake_self, name="Alpha", thread_id="thread-1")

    assert result == {
        "pending": True,
        "backend": "pi",
        "reason": "pending",
        "detail": "TimeoutError: timed out",
        "thread_id": "sid-1",
    }
    assert state.backend_session_name == ""


def test_sessiond_still_reports_a_refused_pi_bridge_as_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _sessiond_state()
    fake_self = _sessiond_self(state)
    monkeypatch.setattr(sessiond_module, "AGENT_BACKEND", "pi")
    monkeypatch.setattr(
        sessiond_module,
        "set_bridge_session_name",
        lambda *_a, **_k: {"ok": False, "error": "bridge pid mismatch"},
    )

    result = Sessiond._set_session_name(fake_self, name="Alpha", thread_id="thread-1")

    assert result["ok"] is False
    assert result["reason"] == "transport"
    assert result["detail"] == "bridge pid mismatch"


def test_sessiond_applies_a_successful_pi_bridge_write(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _sessiond_state()
    fake_self = _sessiond_self(state)
    monkeypatch.setattr(sessiond_module, "AGENT_BACKEND", "pi")
    monkeypatch.setattr(sessiond_module, "set_bridge_session_name", lambda *_a, **_k: {"ok": True, "name": "Alpha"})

    result = Sessiond._set_session_name(fake_self, name="Alpha", thread_id="thread-1")

    assert result == {"ok": True, "backend": "pi", "name": "Alpha", "thread_id": "sid-1"}
    assert state.backend_session_name == "Alpha"
