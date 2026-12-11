from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import codoxear.message_routes as message_routes_module

from codoxear.launch_ledger import POST_LOG_RECOVERY_TRANSCRIPT_MAX_BYTES
from codoxear.launch_ledger import launch_attempt_transcript_payload
from codoxear.message_cursor import MessageCursorError
from codoxear.message_cursor import decode_message_cursor
from codoxear.message_cursor import decode_message_cursor_target
from codoxear.message_cursor import encode_message_cursor
from codoxear.message_routes import MessageRouteDeps
from codoxear.message_routes import handle_messages_export
from codoxear.message_routes import handle_messages_history
from codoxear.message_routes import handle_messages_live
from codoxear.message_routes import handle_messages_live_stream
from codoxear.message_routes import handle_messages_neighbor
from codoxear.message_routes import handle_messages_search
from codoxear.message_routes import handle_messages_tail
from codoxear.message_routes import handle_messages_window
from codoxear.post_log_recovery import POST_LOG_BOUND_BACKEND_STOPPED_TEXT
from codoxear.session_log_runtime import SessionLogRuntimeCoordinator
from codoxear.session_model import Session
from codoxear.rollout_idle import _analyze_log_chunk
from codoxear.rollout_log import _compute_idle_from_log
from codoxear.rollout_log import _find_latest_token_update
from codoxear.session_log_metadata import turn_context_run_settings
from codoxear.util import read_jsonl_from_offset
from codoxear.token_signal import TOKEN_CLEAR

# Fixed HMAC secret so encode/decode are exercised against the real signing
# implementation, preserving the signed-cursor public contract under test.
_SECRET = b"test-message-route-secret"


class _FakeHandler:
    def __init__(self) -> None:
        self.unauthorized = False

    def _unauthorized(self) -> None:
        self.unauthorized = True


def _session(td: str, log_path: Path | None) -> Session:
    return Session(
        session_id="s1",
        thread_id="thread-1",
        broker_pid=1,
        codex_pid=1,
        agent_backend="codex",
        owned=False,
        start_ts=0.0,
        cwd=td,
        log_path=log_path,
        sock_path=Path(td) / "s1.sock",
    )


class _SseHandler:
    def __init__(self) -> None:
        from io import BytesIO
        self.wfile = BytesIO()
        self.headers: list[tuple[str, str]] = []
        self.status = None
        self.unauthorized = False

    def _unauthorized(self) -> None:
        self.unauthorized = True

    def send_response(self, status: int) -> None:
        self.status = status

    def send_header(self, name: str, value: str) -> None:
        self.headers.append((name, value))

    def end_headers(self) -> None:
        return None

    def _attach_disconnect_flush(self, *, after: int = 1) -> None:
        original = self.wfile.flush
        flush_count = 0

        def flush_then_disconnect() -> None:
            nonlocal flush_count
            original()
            flush_count += 1
            if flush_count >= after:
                raise BrokenPipeError()

        self.wfile.flush = flush_then_disconnect


class _TailManager:
    """Manager fake for the tail route: only the methods the handler calls."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def refresh_session_meta(self, _sid: str) -> None:
        return None

    def get_session(self, _sid: str) -> Session:
        return self._session

    def _attach_notification_texts(self, events):
        return events


class _LiveManager:
    """Manager fake for route plumbing tests; no shared-state projection."""

    def __init__(self, session: Session) -> None:
        self._session = session
        self.marked: list[tuple[tuple, dict]] = []

    def refresh_session_meta(self, _sid: str) -> None:
        return None

    def get_session(self, _sid: str) -> Session:
        return self._session

    def mark_log_delta(self, *args, **kwargs) -> None:
        self.marked.append((args, kwargs))

    def _attach_notification_texts(self, events):
        return events


class _OrderedLiveManager(_LiveManager):
    """Production coordinator behind the route-facing manager surface."""

    def __init__(self, session: Session) -> None:
        import threading

        super().__init__(session)
        sessions = {session.session_id: session}
        self._runtime = SessionLogRuntimeCoordinator(
            lock=threading.Lock(),
            sessions=lambda: sessions,
            analyze_log_chunk=_analyze_log_chunk,
            turn_context_run_settings=lambda payload: turn_context_run_settings(
                payload,
                clean_optional_text=lambda value: value.strip() if isinstance(value, str) and value.strip() else None,
                display_reasoning_effort=lambda value: value.strip() if isinstance(value, str) and value.strip() else None,
            ),
            compute_idle_from_log=_compute_idle_from_log,
            read_jsonl_from_offset=read_jsonl_from_offset,
            find_latest_token_update=_find_latest_token_update,
        )

    def mark_log_delta(self, *args, **kwargs) -> bool:
        self.marked.append((args, kwargs))
        return self._runtime.mark_log_delta(*args, **kwargs)


def _deps(**overrides):
    responses: list[tuple[int, dict[str, object]]] = []
    metrics: list[tuple[str, float]] = []

    def json_response(_handler, status: int, payload: dict[str, object]) -> None:
        responses.append((status, payload))

    def encode_cursor(*, kind: str, session, pos: int) -> str:
        return encode_message_cursor(kind=kind, session=session, pos=pos, secret=_SECRET)

    def decode_cursor(token: str, *, kind: str, session) -> int:
        return decode_message_cursor(token, kind=kind, session=session, secret=_SECRET)

    def runtime_snapshot(_sid: str, _session, **_kw):
        # state, busy, queue_len, token
        return {}, False, 0, None

    deps = MessageRouteDeps(
        require_auth=lambda _handler: True,
        set_auth_cookie=lambda _handler: None,
        json_response=json_response,
        launch_attempt_transcript_for_session_id=lambda _sid: None,
        transcript_export_max_bytes=50 * 1024 * 1024,
        transcript_search_max_line_bytes=64 * 1024,
        decode_message_cursor=decode_cursor,
        encode_message_cursor=encode_cursor,
        record_metric=lambda name, value: metrics.append((name, value)),
        message_runtime_snapshot=runtime_snapshot,
    )
    for name, value in overrides.items():
        object.__setattr__(deps, name, value)
    return deps, responses, metrics


def test_messages_neighbor_returns_previous_and_next_without_search_query() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "neighbor.jsonl"
        _write_search_rows(log_path, [("user", "u0"), ("assistant", "a0"), ("user", "u1"), ("user", "u2")])
        session = _session(td, log_path)
        deps, responses, _metrics = _deps()
        manager = _TailManager(session)
        handle_messages_search(_FakeHandler(), session_id="s1", query="q=*&role=user&limit=20", manager=manager, deps=deps)
        _status, body = responses.pop()
        cursors = [match["history_cursor"] for match in body["matches"]]

        handle_messages_neighbor(_FakeHandler(), session_id="s1", query=f"role=user&direction=previous&cursor={cursors[2]}", manager=manager, deps=deps)
        _status, previous = responses.pop()
        handle_messages_neighbor(_FakeHandler(), session_id="s1", query=f"role=user&direction=next&cursor={cursors[0]}", manager=manager, deps=deps)
        _status, following = responses.pop()

    assert previous["same_log"] is True
    assert previous["neighbor"]["text"] == "u1"
    assert following["same_log"] is True
    assert following["neighbor"]["text"] == "u1"
    assert set(previous["neighbor"]) >= {"message_id", "history_cursor", "text", "ts", "same_log"}


def test_messages_neighbor_returns_none_at_boundary() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "neighbor.jsonl"
        _write_search_rows(log_path, [("user", "u0"), ("user", "u1")])
        session = _session(td, log_path)
        deps, responses, _metrics = _deps()
        manager = _TailManager(session)
        handle_messages_search(_FakeHandler(), session_id="s1", query="q=*&role=user&limit=20", manager=manager, deps=deps)
        _status, body = responses.pop()
        cursor = body["matches"][0]["history_cursor"]
        handle_messages_neighbor(_FakeHandler(), session_id="s1", query=f"role=user&direction=previous&cursor={cursor}", manager=manager, deps=deps)
        _status, result = responses.pop()
    assert result == {"neighbor": None, "same_log": False}


def test_messages_neighbor_missing_session_uses_launch_payload() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "recovered.jsonl"
        _write_search_rows(log_path, [("user", "u0"), ("assistant", "a0"), ("user", "u1"), ("user", "u2")])
        payload = {
            "transcript_state": "recovered",
            "thread_id": "launch-thread",
            "log_path": str(log_path),
            "agent_backend": "codex",
            "live_cursor": None,
            "history_cursor": None,
            "events": [],
            "has_older": False,
            "busy": False,
            "queue_len": 0,
            "token": None,
        }
        deps, responses, _metrics = _deps(launch_attempt_transcript_for_session_id=lambda _sid: payload)
        manager = _MissingManager()

        handle_messages_search(_FakeHandler(), session_id="gone", query="q=*&role=user&limit=20", manager=manager, deps=deps)
        _status, body = responses.pop()
        cursors = [match["history_cursor"] for match in body["matches"]]
        assert len(cursors) == 3

        handle_messages_neighbor(_FakeHandler(), session_id="gone", query=f"role=user&direction=previous&cursor={cursors[2]}", manager=manager, deps=deps)
        status, previous = responses.pop()
        handle_messages_neighbor(_FakeHandler(), session_id="gone", query=f"role=user&direction=next&cursor={cursors[0]}", manager=manager, deps=deps)
        _status, following = responses.pop()

    assert status == 200
    assert previous["neighbor"]["text"] == "u1"
    assert previous["same_log"] is True
    assert following["neighbor"]["text"] == "u1"
    assert following["same_log"] is True


def test_messages_neighbor_without_transcript_log_is_boundary_not_404() -> None:
    with tempfile.TemporaryDirectory() as td:
        cursor = encode_message_cursor(kind="history", session=SimpleNamespace(thread_id="thread-1", log_path=Path(td) / "gone.jsonl"), pos=0, secret=_SECRET)
        query = f"role=user&direction=previous&cursor={cursor}"

        # Known session whose log is missing: a boundary, not an unknown session.
        session = _session(td, None)
        deps, responses, _metrics = _deps()
        handle_messages_neighbor(_FakeHandler(), session_id="s1", query=query, manager=_TailManager(session), deps=deps)
        status, body = responses.pop()
        assert (status, body) == (200, {"neighbor": None, "same_log": False})

        # Missing session with a pre-log launch payload: same boundary shape.
        payload = {"transcript_state": "failed", "thread_id": "thread-1", "log_path": None, "events": [], "has_older": False, "busy": False, "queue_len": 0, "token": None}
        deps, responses, _metrics = _deps(launch_attempt_transcript_for_session_id=lambda _sid: payload)
        handle_messages_neighbor(_FakeHandler(), session_id="gone", query=query, manager=_MissingManager(), deps=deps)
        status, body = responses.pop()
        assert (status, body) == (200, {"neighbor": None, "same_log": False})

        # Missing session without any launch record stays 404.
        deps, responses, _metrics = _deps(launch_attempt_transcript_for_session_id=lambda _sid: None)
        handle_messages_neighbor(_FakeHandler(), session_id="gone", query=query, manager=_MissingManager(), deps=deps)
        status, body = responses.pop()
        assert status == 404


def test_messages_neighbor_reaches_rotated_log_in_both_directions() -> None:
    with tempfile.TemporaryDirectory() as td:
        old_path = Path(td) / "old.jsonl"
        current_path = Path(td) / "current.jsonl"
        _write_search_rows(old_path, [("user", "old 0"), ("user", "old 1")])
        _write_search_rows(current_path, [("user", "current 0"), ("user", "current 1")])
        session = _session(td, current_path)
        deps, responses, _metrics = _deps()
        object.__setattr__(deps, "decode_message_cursor_target", lambda token, *, kind, session: decode_message_cursor_target(
            token, kind=kind, session=session, allowed_log_paths=[old_path, current_path], secret=_SECRET
        ))
        manager = _TailManager(session)
        old_anchor = encode_message_cursor(kind="history", session=SimpleNamespace(thread_id=session.thread_id, log_path=old_path), pos=0, secret=_SECRET)
        current_anchor = encode_message_cursor(kind="history", session=session, pos=0, secret=_SECRET)
        with mock.patch.object(message_routes_module, "_session_log_paths_for_search", return_value=[old_path, current_path]):
            handle_messages_neighbor(_FakeHandler(), session_id="s1", query=f"role=user&direction=next&cursor={old_anchor}", manager=manager, deps=deps)
            _status, next_result = responses.pop()
            handle_messages_neighbor(_FakeHandler(), session_id="s1", query=f"role=user&direction=previous&cursor={current_anchor}", manager=manager, deps=deps)
            _status, previous_result = responses.pop()

    assert next_result["neighbor"]["text"] == "old 1"
    assert next_result["same_log"] is False
    assert previous_result["neighbor"]["text"] == "old 1"
    assert previous_result["same_log"] is False


def test_messages_tail_returns_signed_live_and_history_cursors() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "rollout.jsonl"
        rows = [
            {"type": "event_msg", "payload": {"type": "user_message", "message": "hello"}, "ts": 1.0},
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "world"}],
                    "phase": "final_answer",
                },
                "ts": 2.0,
            },
        ]
        log_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        session = _session(td, log_path)

        deps, responses, metrics = _deps()
        handle_messages_tail(
            _FakeHandler(),
            session_id="s1",
            query="limit=20",
            manager=_TailManager(session),
            deps=deps,
        )

    assert len(responses) == 1
    status, body = responses[0]
    assert status == 200
    # Only two rows and limit=20 -> no older page, so no history cursor on the page.
    assert body["history_cursor"] is None
    live_cursor = body["live_cursor"]
    assert isinstance(live_cursor, str)
    # Strengthen: the live cursor is a real signed cursor that decodes for this session.
    assert decode_message_cursor(live_cursor, kind="live", session=session, secret=_SECRET) >= 0
    assert [event["role"] for event in body["events"]] == ["user", "assistant"]
    assert body["events"][0]["text"] == "hello"
    assert body["events"][1]["text"] == "world"
    # The first event carries a per-event signed history cursor.
    ev0_cursor = body["events"][0].get("history_cursor")
    assert isinstance(ev0_cursor, str)
    assert decode_message_cursor(ev0_cursor, kind="history", session=session, secret=_SECRET) >= 0
    assert body["busy"] is False
    assert body["queue_len"] == 0
    assert body["token"] is None
    assert "diag" not in body
    assert metrics and metrics[0][0] == "api_messages_init_ms"



def test_messages_tail_reuses_unchanged_bounded_page() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "rollout.jsonl"
        log_path.write_text(
            json.dumps({"type": "event_msg", "payload": {"type": "user_message", "message": "hello"}}) + "\n",
            encoding="utf-8",
        )
        session = _session(td, log_path)
        deps, responses, _metrics = _deps()
        manager = _TailManager(session)

        with mock.patch.object(
            message_routes_module._rollout_log,
            "_read_chat_page_reverse",
            wraps=message_routes_module._rollout_log._read_chat_page_reverse,
        ) as reader:
            handle_messages_tail(_FakeHandler(), session_id="s1", query="limit=20", manager=manager, deps=deps)
            handle_messages_tail(_FakeHandler(), session_id="s1", query="limit=20", manager=manager, deps=deps)

    assert reader.call_count == 1
    assert [status for status, _body in responses] == [200, 200]


def test_messages_live_stream_sets_sse_headers_and_sends_initial_tail() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "rollout.jsonl"
        log_path.write_text(
            json.dumps({"type": "event_msg", "payload": {"type": "user_message", "message": "hello"}}) + "\n",
            encoding="utf-8",
        )
        session = _session(td, log_path)
        deps, _responses, _metrics = _deps()
        handler = _SseHandler()
        handler._attach_disconnect_flush()
        handle_messages_live_stream(
            handler,
            session_id="s1",
            query="",
            manager=_TailManager(session),
            deps=deps,
        )
    assert handler.status == 200
    assert ("Content-Type", "text/event-stream") in handler.headers
    assert ("Cache-Control", "no-cache") in handler.headers
    assert ("Connection", "keep-alive") in handler.headers
    raw = handler.wfile.getvalue().decode("utf-8")
    assert raw.startswith("event: message\ndata: ")
    payload = json.loads(raw.split("data: ", 1)[1].split("\n", 1)[0])
    assert [event["text"] for event in payload["events"]] == ["hello"]
    assert payload["live_cursor"]


def test_messages_live_stream_pushes_records_appended_after_initial_event(monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "rollout.jsonl"
        user_row = {"type": "event_msg", "payload": {"type": "user_message", "message": "hello"}, "ts": 1.0}
        log_path.write_text(json.dumps(user_row) + "\n", encoding="utf-8")
        session = _session(td, log_path)
        cursor = encode_message_cursor(kind="live", session=session, pos=log_path.stat().st_size, secret=_SECRET)
        deps, _responses, _metrics = _deps()
        handler = _SseHandler()
        handler._attach_disconnect_flush(after=2)
        appended = False

        def append_once(_seconds: float) -> None:
            nonlocal appended
            if appended:
                return
            appended = True
            assistant_row = {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "world"}],
                    "phase": "final_answer",
                },
                "ts": 2.0,
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(assistant_row) + "\n")

        monkeypatch.setattr("codoxear.message_routes.time.sleep", append_once)
        handle_messages_live_stream(
            handler,
            session_id="s1",
            query=f"cursor={cursor}",
            manager=_LiveManager(session),
            deps=deps,
        )

    message_payloads = [
        json.loads(block.split("data: ", 1)[1])
        for block in handler.wfile.getvalue().decode("utf-8").strip().split("\n\n")
        if block.startswith("event: message")
    ]
    assert message_payloads[0]["events"] == []
    assert [event["text"] for event in message_payloads[1]["events"]] == ["world"]
    assert message_payloads[1]["live_cursor"] != message_payloads[0]["live_cursor"]


def test_messages_live_rejects_bad_cursor_without_mutating_log_state() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "rollout.jsonl"
        log_path.write_text("", encoding="utf-8")
        session = _session(td, log_path)

        deps, responses, _metrics = _deps()
        manager = _LiveManager(session)
        handle_messages_live(
            _FakeHandler(),
            session_id="s1",
            query="cursor=not-a-valid-cursor",
            manager=manager,
            deps=deps,
        )

    assert responses == [(409, {"error": "cursor_invalid"})]
    # The bad cursor must short-circuit before any log mutation.
    assert manager.marked == []


def test_messages_live_streams_new_events_after_valid_cursor() -> None:
    # Regression: the live route must pass an explicit read bound to the JSONL
    # reader. A dropped max_bytes broke every live poll on a bound cursor
    # (TypeError) while tail-only tests stayed green.
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "rollout.jsonl"
        rows = [
            {"type": "event_msg", "payload": {"type": "user_message", "message": "hello"}, "ts": 1.0},
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "world"}],
                    "phase": "final_answer",
                },
                "ts": 2.0,
            },
        ]
        log_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        session = _session(td, log_path)

        deps, responses, metrics = _deps()
        manager = _LiveManager(session)
        cursor = encode_message_cursor(kind="live", session=session, pos=0, secret=_SECRET)
        handle_messages_live(
            _FakeHandler(),
            session_id="s1",
            query=f"cursor={cursor}",
            manager=manager,
            deps=deps,
        )

    assert len(responses) == 1
    status, body = responses[0]
    assert status == 200
    assert [event["role"] for event in body["events"]] == ["user", "assistant"]
    assert body["events"][1]["text"] == "world"
    assert "diag" not in body
    next_cursor = body["live_cursor"]
    assert isinstance(next_cursor, str)
    assert decode_message_cursor(next_cursor, kind="live", session=session, secret=_SECRET) > 0
    # The consumed delta must be marked so busy/idle caches advance.
    assert manager.marked and manager.marked[0][1]["new_off"] > 0
    assert metrics and metrics[0][0] == "api_messages_poll_ms"


def test_tail_cursor_leaves_partial_oversized_reply_for_live_delivery(tmp_path):
    log_path = tmp_path / "pi.jsonl"
    user = {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "first"}]}}
    log_path.write_text(json.dumps(user) + "\n")
    user_end = log_path.stat().st_size
    text = "x" * (3 * 1024 * 1024 + 512)
    row = {"type": "message", "message": {"role": "assistant", "stopReason": "stop", "content": [{"type": "text", "text": text}]}}
    with log_path.open("a") as out:
        out.write(json.dumps(row))  # A valid JSON object, but not committed JSONL yet.
    session = _session(str(tmp_path), log_path)
    session.agent_backend = "pi"
    manager = _LiveManager(session)
    deps, responses, _metrics = _deps()
    handle_messages_tail(_FakeHandler(), session_id="s1", query="", manager=manager, deps=deps)
    status, tail = responses.pop()
    assert status == 200
    assert [event["text"] for event in tail["events"]] == ["first"]
    assert decode_message_cursor(tail["live_cursor"], kind="live", session=session, secret=_SECRET) == user_end

    with log_path.open("a") as out:
        out.write("\n")
    handle_messages_live(_FakeHandler(), session_id="s1", query=f"cursor={tail['live_cursor']}", manager=manager, deps=deps)
    status, live = responses.pop()
    assert status == 200
    assert [event["text"] for event in live["events"]] == [text]
    assert decode_message_cursor(live["live_cursor"], kind="live", session=session, secret=_SECRET) == log_path.stat().st_size


def test_messages_live_pi_preserves_ordered_boundaries_and_invocation_counts() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "pi.jsonl"
        rows = [
            {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "first"}]}},
            {"type": "message", "message": {"role": "assistant", "stopReason": "stop", "content": [{"type": "text", "text": "done"}]}},
            {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "second"}]}},
            {"type": "message", "message": {"role": "assistant", "stopReason": "toolUse", "content": [
                {"type": "thinking", "thinking": "plan"},
                {"type": "toolCall", "id": "one", "name": "read", "arguments": {}},
                {"type": "toolCall", "id": "two", "name": "bash", "arguments": {}},
            ]}},
        ]
        log_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        session = _session(td, log_path)
        session.agent_backend = "pi"
        deps, responses, _metrics = _deps()
        cursor = encode_message_cursor(kind="live", session=session, pos=0, secret=_SECRET)
        handle_messages_live(_FakeHandler(), session_id="s1", query=f"cursor={cursor}", manager=_OrderedLiveManager(session), deps=deps)

    status, body = responses.pop()
    assert status == 200
    assert body["turn_boundaries"] == ["start", "end", "start"]
    assert body["turn_activity"] is True
    assert body["meta_delta"] == {"thinking": 1, "thinking_tokens": 0, "tool": 2, "system": 0}


def test_messages_live_at_eof_skips_jsonl_reopen() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "rollout.jsonl"
        log_path.write_text(json.dumps({"type": "event_msg", "payload": {"type": "user_message", "message": "hello"}}) + "\n", encoding="utf-8")
        session = _session(td, log_path)
        eof = log_path.stat().st_size
        cursor = encode_message_cursor(kind="live", session=session, pos=eof, secret=_SECRET)
        deps, responses, _metrics = _deps()

        with mock.patch.object(message_routes_module._rollout_log, "_read_jsonl_records_from_offset") as reader:
            handle_messages_live(
                _FakeHandler(),
                session_id="s1",
                query=f"cursor={cursor}",
                manager=_LiveManager(session),
                deps=deps,
            )

        reader.assert_not_called()
    assert len(responses) == 1
    status, body = responses[0]
    assert status == 200
    assert body["events"] == []
    assert decode_message_cursor(body["live_cursor"], kind="live", session=session, secret=_SECRET) == eof


def test_messages_live_unknown_cc_usage_clears_stale_session_token() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "cc.jsonl"
        known = {
            "type": "assistant",
            "sessionId": "thread-1",
            "timestamp": "2026-07-07T00:00:00.000Z",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "older"}],
                "stop_reason": "end_turn",
                "model": "claude-sonnet-4-5",
                "usage": {"input_tokens": 512},
            },
        }
        unknown = {
            "type": "assistant",
            "sessionId": "thread-1",
            "timestamp": "2026-07-07T00:01:00.000Z",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "newer"}],
                "stop_reason": "end_turn",
                "model": "claude-unmapped-9",
                "usage": {"input_tokens": 12000},
            },
        }
        log_path.write_text(json.dumps(known) + "\n", encoding="utf-8")
        cursor_pos = log_path.stat().st_size
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(unknown) + "\n")
        session = _session(td, log_path)
        session.agent_backend = "cc"
        session.token = {"tokens_in_context": 512}
        seen_token_updates = []

        def runtime_snapshot(_sid: str, live_session, **kw):
            seen_token_updates.append(kw.get("token_update"))
            return {}, False, 0, live_session.token

        deps, responses, _metrics = _deps(message_runtime_snapshot=runtime_snapshot)
        manager = _OrderedLiveManager(session)
        cursor = encode_message_cursor(kind="live", session=session, pos=cursor_pos, secret=_SECRET)
        handle_messages_live(
            _FakeHandler(),
            session_id="s1",
            query=f"cursor={cursor}",
            manager=manager,
            deps=deps,
        )

    assert len(responses) == 1
    status, body = responses[0]
    assert status == 200
    assert seen_token_updates == [TOKEN_CLEAR]
    assert session.token is None
    assert body["token"] is None


def test_messages_tail_missing_session_returns_launch_payload_or_404() -> None:
    # Strengthens coverage of the unknown-session branch in the tail route.
    deps, responses, _metrics = _deps(
        launch_attempt_transcript_for_session_id=lambda _sid: {"transcript_state": "pending_bind", "events": []},
    )

    class _MissingManager:
        def refresh_session_meta(self, _sid: str) -> None:
            return None

        def get_session(self, _sid: str):
            return None

    handle_messages_tail(
        _FakeHandler(),
        session_id="nope",
        query="limit=20",
        manager=_MissingManager(),
        deps=deps,
    )
    assert responses == [(200, {"transcript_state": "pending_bind", "events": [], "activity": None})]


def _post_log_recovery_payload(log_path: Path) -> dict[str, object]:
    return {
        "transcript_state": "failed",
        "session_id": "broker-123",
        "thread_id": "thread-recovered",
        "log_path": str(log_path),
        "live_cursor": None,
        "history_cursor": None,
        "events": [
            {"role": "user", "text": "POST_LOG_BOUND_DEATH_SENTINEL", "ts": 1.0, "_before_byte": 0},
            {
                "role": "assistant",
                "text": POST_LOG_BOUND_BACKEND_STOPPED_TEXT,
                "ts": 2.0,
                "message_class": "error",
                "codoxear_lifecycle": "backend_stopped_after_log_bind",
            },
        ],
        "has_older": False,
        "busy": False,
        "queue_len": 0,
        "token": None,
    }


class _MissingManager:
    def refresh_session_meta(self, _sid: str) -> None:
        return None

    def get_session(self, _sid: str):
        return None

    def _attach_notification_texts(self, events):
        return events

    def mark_log_delta(self, *args, **kwargs) -> None:
        raise AssertionError("missing-session recovery route must not mutate live log state")


def test_post_log_recovery_missing_session_routes_share_payload() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "post-log.jsonl"
        rows = [
            {"type": "session", "id": "thread-recovered"},
            {"type": "event_msg", "payload": {"type": "user_message", "message": "POST_LOG_BOUND_DEATH_SENTINEL"}, "ts": 1.0},
        ]
        log_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        payload = _post_log_recovery_payload(log_path)
        deps, responses, metrics = _deps(launch_attempt_transcript_for_session_id=lambda _sid: payload)
        manager = _MissingManager()

        handle_messages_tail(_FakeHandler(), session_id="broker-123", query="limit=20", manager=manager, deps=deps)
        tail_status, tail_body = responses.pop()
        assert tail_status == 200
        assert [ev["role"] for ev in tail_body["events"]] == ["user", "assistant"]
        assert tail_body["events"][0]["text"] == "POST_LOG_BOUND_DEATH_SENTINEL"
        assert "_before_byte" not in tail_body["events"][0]
        assert isinstance(tail_body["events"][0].get("history_cursor"), str)
        assert tail_body["events"][1]["message_class"] == "error"
        assert tail_body["busy"] is False
        assert metrics and metrics[-1][0] == "api_messages_init_ms"

        handle_messages_search(_FakeHandler(), session_id="broker-123", query="q=POST_LOG_BOUND_DEATH_SENTINEL&limit=20", manager=manager, deps=deps)
        search_status, search_body = responses.pop()
        assert search_status == 200
        assert search_body["match_count"] == 1
        assert search_body["matches"][0]["text"] == "POST_LOG_BOUND_DEATH_SENTINEL"
        assert isinstance(search_body["matches"][0].get("history_cursor"), str)
        assert isinstance(search_body["matches"][0].get("load_cursor"), str)

        handle_messages_search(_FakeHandler(), session_id="broker-123", query="q=stopped before completing&limit=20", manager=manager, deps=deps)
        error_search_status, error_search_body = responses.pop()
        assert error_search_status == 200
        assert error_search_body["match_count"] == 1
        assert error_search_body["matches"][0]["message_class"] == "error"

        handle_messages_export(_FakeHandler(), session_id="broker-123", manager=manager, deps=deps)
        export_status, export_body = responses.pop()
        assert export_status == 200
        assert export_body["event_count"] == 2
        assert [ev["role"] for ev in export_body["events"]] == ["user", "assistant"]

        handle_messages_history(_FakeHandler(), session_id="broker-123", query="cursor=unused", manager=manager, deps=deps)
        history_status, history_body = responses.pop()
        assert history_status == 200
        assert history_body["has_older"] is False
        assert [ev["role"] for ev in history_body["events"]] == ["user", "assistant"]

        handle_messages_live(_FakeHandler(), session_id="broker-123", query="cursor=unused", manager=manager, deps=deps)
        live_status, live_body = responses.pop()
        assert live_status == 200
        assert live_body["live_cursor"] is None
        assert live_body["turn_end"] is True
        assert live_body["busy"] is False
        assert [ev["role"] for ev in live_body["events"]] == ["user", "assistant"]


def test_pre_log_failed_launch_missing_session_search_remains_payload_only() -> None:
    payload = {
        "transcript_state": "failed",
        "thread_id": "launch-pre-log",
        "log_path": None,
        "live_cursor": None,
        "history_cursor": None,
        "events": [
            {"role": "user", "text": "submitted before launch", "ts": 1.0},
            {"role": "assistant", "text": "Session launch failed before a transcript log was created. PRE_LOG_ERROR_SENTINEL", "ts": 2.0, "message_class": "error"},
        ],
        "has_older": False,
        "busy": False,
        "queue_len": 0,
        "token": None,
    }
    deps, responses, _metrics = _deps(launch_attempt_transcript_for_session_id=lambda _sid: payload)

    handle_messages_search(
        _FakeHandler(),
        session_id="launch-pre-log",
        query="q=PRE_LOG_ERROR_SENTINEL&limit=20",
        manager=_MissingManager(),
        deps=deps,
    )

    assert responses
    status, body = responses[-1]
    assert status == 200
    assert body["match_count"] == 1
    assert body["match_count_truncated"] is False
    assert body["matches"][0]["message_class"] == "error"
    assert body["matches"][0]["text"].endswith("PRE_LOG_ERROR_SENTINEL")


def test_large_post_log_recovery_tail_exposes_usable_history_cursor() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "large-post-log.jsonl"
        first = {"type": "event_msg", "ts": 1.0, "payload": {"type": "user_message", "message": "FIRST_EVENT_SENTINEL"}}
        filler = {"type": "debug", "payload": "x" * 4096}
        with log_path.open("w", encoding="utf-8") as f:
            f.write(json.dumps(first, separators=(",", ":")) + "\n")
            filler_line = json.dumps(filler, separators=(",", ":")) + "\n"
            while f.tell() <= POST_LOG_RECOVERY_TRANSCRIPT_MAX_BYTES + 4096:
                f.write(filler_line)

        rec = {
            "launch_id": "launch-large-post-log",
            "session_id": "broker-large",
            "thread_id": "thread-large",
            "state": "failed",
            "stage": "broker_exit_after_log_bind",
            "error": "backend stopped after binding a transcript log",
            "agent_backend": "codex",
            "cwd": td,
            "created_ts": 1.0,
            "updated_ts": 3.0,
            "log_path": str(log_path),
        }
        payload = launch_attempt_transcript_payload(rec)

        payload_texts = [ev.get("text") for ev in payload["events"]]
        assert payload_texts == [POST_LOG_BOUND_BACKEND_STOPPED_TEXT]
        assert "FIRST_EVENT_SENTINEL" not in payload_texts
        assert payload["has_older"] is True
        assert payload["history_cursor"] is None
        assert isinstance(payload.get("_history_before_byte"), int)

        deps, responses, _metrics = _deps(launch_attempt_transcript_for_session_id=lambda _sid: payload)
        manager = _MissingManager()
        handle_messages_tail(_FakeHandler(), session_id="broker-large", query="limit=20", manager=manager, deps=deps)
        tail_status, tail_body = responses.pop()
        assert tail_status == 200
        assert "_history_before_byte" not in tail_body
        assert tail_body["has_older"] is True
        assert isinstance(tail_body["history_cursor"], str) and tail_body["history_cursor"]
        cursor_session = SimpleNamespace(thread_id="thread-large", log_path=log_path)
        assert decode_message_cursor(tail_body["history_cursor"], kind="history", session=cursor_session, secret=_SECRET) == payload["_history_before_byte"]
        assert [ev.get("text") for ev in tail_body["events"]] == [POST_LOG_BOUND_BACKEND_STOPPED_TEXT]
        lifecycle_event = tail_body["events"][0]
        assert lifecycle_event.get("codoxear_lifecycle") == "backend_stopped_after_log_bind"
        assert isinstance(lifecycle_event.get("history_cursor"), str) and lifecycle_event["history_cursor"]
        assert decode_message_cursor(lifecycle_event["history_cursor"], kind="history", session=cursor_session, secret=_SECRET) == payload["_history_before_byte"]

        handle_messages_search(
            _FakeHandler(),
            session_id="broker-large",
            query="q=FIRST_EVENT_SENTINEL&limit=20",
            manager=manager,
            deps=deps,
        )
        search_status, search_body = responses.pop()
        assert search_status == 200
        assert search_body["match_count"] == 1
        assert search_body["match_count_truncated"] is False
        assert [match.get("text") for match in search_body["matches"]] == ["FIRST_EVENT_SENTINEL"]
        head_match = search_body["matches"][0]
        assert isinstance(head_match.get("history_cursor"), str) and head_match["history_cursor"]
        assert decode_message_cursor(head_match["history_cursor"], kind="history", session=cursor_session, secret=_SECRET) == 0
        assert isinstance(head_match.get("load_cursor"), str) and head_match["load_cursor"]
        assert decode_message_cursor(head_match["load_cursor"], kind="history", session=cursor_session, secret=_SECRET) > 0

        handle_messages_search(
            _FakeHandler(),
            session_id="broker-large",
            query=f"q=FIRST_EVENT_SENTINEL&limit=20&before={tail_body['history_cursor']}",
            manager=manager,
            deps=deps,
        )
        before_search_status, before_search_body = responses.pop()
        assert before_search_status == 200
        assert before_search_body["match_count"] == 1
        assert [match.get("text") for match in before_search_body["matches"]] == ["FIRST_EVENT_SENTINEL"]
        assert isinstance(before_search_body["matches"][0].get("load_cursor"), str)

        handle_messages_search(
            _FakeHandler(),
            session_id="broker-large",
            query="q=stopped before completing&limit=20",
            manager=manager,
            deps=deps,
        )
        lifecycle_search_status, lifecycle_search_body = responses.pop()
        assert lifecycle_search_status == 200
        assert lifecycle_search_body["match_count"] == 1
        assert [match.get("text") for match in lifecycle_search_body["matches"]] == [POST_LOG_BOUND_BACKEND_STOPPED_TEXT]
        assert lifecycle_search_body["matches"][0]["message_class"] == "error"

        handle_messages_history(
            _FakeHandler(),
            session_id="broker-large",
            query=f"cursor={lifecycle_event['history_cursor']}&limit=20",
            manager=manager,
            deps=deps,
        )
        history_status, history_body = responses.pop()
        assert history_status == 200
        assert "_history_before_byte" not in history_body
        history_texts = [ev.get("text") for ev in history_body["events"]]
        assert "FIRST_EVENT_SENTINEL" in history_texts
        assert POST_LOG_BOUND_BACKEND_STOPPED_TEXT not in history_texts


def test_messages_export_active_session_retains_size_cap() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "oversize.jsonl"
        log_path.write_text("x" * 32, encoding="utf-8")
        session = _session(td, log_path)
        deps, responses, _metrics = _deps(transcript_export_max_bytes=8)
        manager = _TailManager(session)

        handle_messages_export(_FakeHandler(), session_id="s1", manager=manager, deps=deps)

    assert responses
    status, body = responses[-1]
    assert status == 413
    assert body["max_bytes"] == 8
    assert "too large to export" in str(body["error"])


def test_messages_export_missing_recovery_session_retains_size_cap() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "oversize.jsonl"
        log_path.write_text("x" * 32, encoding="utf-8")
        payload = _post_log_recovery_payload(log_path)
        deps, responses, _metrics = _deps(
            launch_attempt_transcript_for_session_id=lambda _sid, **_kw: payload,
            transcript_export_max_bytes=8,
        )

        handle_messages_export(_FakeHandler(), session_id="broker-123", manager=_MissingManager(), deps=deps)

    assert responses
    status, body = responses[-1]
    assert status == 413
    assert body["max_bytes"] == 8


def test_messages_live_requires_cursor() -> None:
    # Strengthens coverage: missing cursor -> 400 before any log mutation.
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "rollout.jsonl"
        log_path.write_text("", encoding="utf-8")
        session = _session(td, log_path)

        deps, responses, _metrics = _deps()
        manager = _LiveManager(session)
        handle_messages_live(
            _FakeHandler(),
            session_id="s1",
            query="",
            manager=manager,
            deps=deps,
        )

    assert responses == [(400, {"error": "cursor required"})]
    assert manager.marked == []


def _cc_user_row(text: str = "silent", *, ts: str = "2026-07-04T00:00:00.000Z") -> dict:
    return {
        "type": "user",
        "sessionId": "s1",
        "timestamp": ts,
        "cwd": "/repo",
        "message": {"role": "user", "content": [{"type": "text", "text": text}]},
    }


def _cc_turn_duration_row(*, ts: str = "2026-07-04T00:00:03.000Z") -> dict:
    return {
        "type": "system",
        "subtype": "turn_duration",
        "sessionId": "s1",
        "timestamp": ts,
        "durationMs": 1234,
    }


def test_messages_live_cc_split_turn_duration_emits_no_response() -> None:
    # Route-level regression for the live polling split close that previously
    # left Claude Code turns with no visible result. The user row is delivered
    # in one poll; the system/turn_duration close arrives in the next poll.
    # Before the fix the public live route used the Codex-only prior-turn
    # context helper, which yields (None, False) for CC user rows, so the
    # close-only delta injected no no-response assistant error and the browser
    # went idle with no result. The route must use the CC-aware prior-turn
    # context and emit the no-response event on the second poll.
    from codoxear.rollout_chat_events import _NO_RESPONSE_TEXT

    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "cc-session.jsonl"
        log_path.write_text(json.dumps(_cc_user_row("silent")) + "\n", encoding="utf-8")
        session = _session(td, log_path)
        session.agent_backend = "cc"

        deps, responses, _metrics = _deps()
        manager = _LiveManager(session)
        cursor0 = encode_message_cursor(kind="live", session=session, pos=0, secret=_SECRET)
        handle_messages_live(
            _FakeHandler(),
            session_id="s1",
            query=f"cursor={cursor0}",
            manager=manager,
            deps=deps,
        )
        assert len(responses) == 1
        _status1, body1 = responses[0]
        assert [ev["role"] for ev in body1["events"]] == ["user"]
        cursor1 = body1["live_cursor"]
        assert isinstance(cursor1, str)
        responses.clear()

        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_cc_turn_duration_row()) + "\n")

        handle_messages_live(
            _FakeHandler(),
            session_id="s1",
            query=f"cursor={cursor1}",
            manager=manager,
            deps=deps,
        )
        assert len(responses) == 1
        status2, body2 = responses[0]
        assert status2 == 200
        roles = [ev["role"] for ev in body2["events"]]
        assert roles == ["assistant"], roles
        assert body2["events"][0]["text"] == _NO_RESPONSE_TEXT
        assert body2["events"][0]["message_class"] == "info"


def test_messages_live_cc_split_prior_answer_suppresses_no_response() -> None:
    # Same split, but the assistant answered in the first poll. The CC-aware
    # prior-turn context must record the visible assistant event so the later
    # close does not false-inject a no-response row. Preserves existing
    # answered-turn behavior.
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "cc-session.jsonl"
        rows = [
            {
                "type": "user",
                "sessionId": "s1",
                "timestamp": "2026-07-04T00:00:00.000Z",
                "cwd": td,
                "message": {"role": "user", "content": [{"type": "text", "text": "answer"}]},
            },
            {
                "type": "assistant",
                "sessionId": "s1",
                "timestamp": "2026-07-04T00:00:01.000Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "answered"}],
                    "stop_reason": "end_turn",
                },
            },
        ]
        log_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        session = _session(td, log_path)
        session.agent_backend = "cc"

        deps, responses, _metrics = _deps()
        manager = _LiveManager(session)
        cursor0 = encode_message_cursor(kind="live", session=session, pos=0, secret=_SECRET)
        handle_messages_live(
            _FakeHandler(),
            session_id="s1",
            query=f"cursor={cursor0}",
            manager=manager,
            deps=deps,
        )
        assert len(responses) == 1
        _status1, body1 = responses[0]
        assert [ev["role"] for ev in body1["events"]] == ["user", "assistant"]
        cursor1 = body1["live_cursor"]
        responses.clear()

        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_cc_turn_duration_row()) + "\n")

        handle_messages_live(
            _FakeHandler(),
            session_id="s1",
            query=f"cursor={cursor1}",
            manager=manager,
            deps=deps,
        )
        assert len(responses) == 1
        _status2, body2 = responses[0]
        assert body2["events"] == []


def test_messages_unauthorized_short_circuits() -> None:
    # Strengthens coverage: auth gate precedes all manager work.
    deps, responses, _metrics = _deps(require_auth=lambda _handler: False)
    handler = _FakeHandler()

    class _TouchManager:
        def __init__(self) -> None:
            self.touched = False

        def refresh_session_meta(self, _sid: str) -> None:
            self.touched = True

    manager = _TouchManager()
    handle_messages_tail(
        handler,
        session_id="s1",
        query="limit=20",
        manager=manager,
        deps=deps,
    )
    assert handler.unauthorized is True
    assert responses == []
    assert manager.touched is False


def _write_search_rows(path: Path, rows: list[tuple[str, str]]) -> None:
    payloads = []
    for index, (role, text) in enumerate(rows):
        if role == "user":
            payloads.append({"type": "event_msg", "payload": {"type": "user_message", "message": text}, "ts": float(index)})
        else:
            payloads.append({
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                    "phase": "final_answer",
                },
                "ts": float(index),
            })
    path.write_text("".join(json.dumps(row) + "\n" for row in payloads), encoding="utf-8")


def test_search_contract_has_exact_total_normalized_snippets_role_and_before_paging() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "search.jsonl"
        _write_search_rows(log_path, [
            ("user", "first Needle from user"),
            ("assistant", "assistant context " + "x" * 50 + " NEEDLE " + "y" * 50),
            ("user", "last needle from user"),
        ])
        session = _session(td, log_path)
        deps, responses, _metrics = _deps()
        manager = _TailManager(session)

        handle_messages_search(_FakeHandler(), session_id="s1", query="q=needle&limit=2", manager=manager, deps=deps)
        status, body = responses.pop()
        assert status == 200
        assert body["total"] == 3
        assert body["truncated"] is True
        assert [match["role"] for match in body["matches"]] == ["user", "assistant"]
        assert all(isinstance(match["message_id"], str) for match in body["matches"])
        assert all(isinstance(match["before_byte"], str) for match in body["matches"])
        assert len(body["matches"][1]["snippet"]) <= 60
        assert "needle" in body["matches"][1]["snippet"].casefold()

        boundary = body["matches"][1]["before_byte"]
        handle_messages_search(
            _FakeHandler(),
            session_id="s1",
            query=f"q=*&role=user&before={boundary}&limit=200",
            manager=manager,
            deps=deps,
        )
        _status, prefix = responses.pop()
        assert prefix["total"] == 1
        assert [match["snippet"] for match in prefix["matches"]] == ["first Needle from user"]

        handle_messages_search(_FakeHandler(), session_id="s1", query="q=needle&role=assistant&limit=200", manager=manager, deps=deps)
        _status, assistants = responses.pop()
        assert assistants["total"] == 1
        assert assistants["matches"][0]["role"] == "assistant"


def test_messages_window_straddles_search_cursor_and_stays_bounded() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "window.jsonl"
        rows = [("user" if index % 2 == 0 else "assistant", f"message {index}" + (" TARGET" if index == 40 else "")) for index in range(90)]
        _write_search_rows(log_path, rows)
        session = _session(td, log_path)
        deps, responses, _metrics = _deps()
        manager = _TailManager(session)

        handle_messages_search(_FakeHandler(), session_id="s1", query="q=TARGET&limit=1", manager=manager, deps=deps)
        _status, search = responses.pop()
        cursor = search["matches"][0]["before_byte"]
        handle_messages_window(
            _FakeHandler(),
            session_id="s1",
            query=f"cursor={cursor}&before=3&after=4",
            manager=manager,
            deps=deps,
        )
        status, window = responses.pop()
        assert status == 200
        assert window["jumped_window"] is True
        assert window["has_older"] is True
        assert window["has_newer"] is True
        assert len(window["events"]) == 8  # 3 before + target + 4 after
        target_index = next(index for index, event in enumerate(window["events"]) if "TARGET" in event["text"])
        assert target_index == 3
        assert all(isinstance(event.get("history_cursor"), str) for event in window["events"])


def test_messages_neighbor_and_window_reach_rotated_logs_for_all_backends() -> None:
    """Full server-side navigation chain against real rotated-log discovery.

    search resolves user matches, neighbor resolves the cross-log previous
    target with same_log False, and window materializes the rotated log via
    the production cursor-target wiring (allowed paths come from
    session_log_paths_for_search, exactly as server.py wires it).
    """
    import os

    from codoxear.transcript_search import session_log_paths_for_search

    def _codex_rows(_sid: str, texts: list[str]) -> list[dict]:
        return [{"type": "event_msg", "payload": {"type": "user_message", "message": text}, "ts": float(index)} for index, text in enumerate(texts)]

    def _pi_rows(sid: str, texts: list[str]) -> list[dict]:
        rows: list[dict] = [{"type": "session", "id": sid, "cwd": "/repo"}]
        rows.extend({"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": text}]}} for text in texts)
        return rows

    def _cc_rows(sid: str, texts: list[str]) -> list[dict]:
        rows: list[dict] = [{"type": "system", "sessionId": sid, "cwd": "/repo"}]
        rows.extend({"type": "user", "sessionId": sid, "timestamp": "2026-06-11T00:00:00.000Z", "cwd": "/repo", "message": {"role": "user", "content": text}} for text in texts)
        return rows

    codex_sid = "12345678-1234-1234-1234-123456789abc"
    cases = [
        ("codex", codex_sid, ("sessions", f"rollout-2026-01-01T00-00-00-{codex_sid}.jsonl"), ("sessions", f"rollout-2026-01-02T00-00-00-{codex_sid}.jsonl"), _codex_rows),
        ("pi", "pi-session-1", (".pi/agent/sessions/--repo--", "2026-01-01_old.jsonl"), (".pi/agent/sessions/--repo--", "2026-01-02_cur.jsonl"), _pi_rows),
        ("cc", "cc-session-1", ("projects/-repo", "old.jsonl"), ("projects/-repo", "cur.jsonl"), _cc_rows),
    ]
    for backend, sid, (old_dir, old_name), (cur_dir, cur_name), rows_fn in cases:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            old_path = root / old_dir / old_name
            cur_path = root / cur_dir / cur_name
            for path, text in ((old_path, f"old {backend}"), (cur_path, f"new {backend}")):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(json.dumps(row) + "\n" for row in rows_fn(sid, [text])), encoding="utf-8")
            os.utime(old_path, (1, 1))
            os.utime(cur_path, (2, 2))
            session = Session(
                session_id="s1",
                thread_id=sid,
                broker_pid=1,
                codex_pid=1,
                agent_backend=backend,
                owned=False,
                start_ts=0.0,
                cwd=td,
                log_path=cur_path,
                sock_path=root / "s1.sock",
            )

            def _production_decode_target(token: str, *, kind: str, session=session):
                paths = session_log_paths_for_search(session.log_path, agent_backend=session.agent_backend, session_id=session.thread_id)
                return decode_message_cursor_target(token, kind=kind, session=session, allowed_log_paths=paths, secret=_SECRET)

            deps, responses, _metrics = _deps()
            object.__setattr__(deps, "decode_message_cursor_target", _production_decode_target)
            manager = _TailManager(session)

            handle_messages_search(_FakeHandler(), session_id="s1", query="q=*&role=user&limit=20", manager=manager, deps=deps)
            _status, search = responses.pop()
            texts = [match["text"] for match in search["matches"]]
            assert texts == [f"old {backend}", f"new {backend}"], backend
            current_anchor = search["matches"][1]["history_cursor"]

            handle_messages_neighbor(_FakeHandler(), session_id="s1", query=f"role=user&direction=previous&cursor={current_anchor}", manager=manager, deps=deps)
            _status, neighbor = responses.pop()
            assert neighbor["neighbor"]["text"] == f"old {backend}", backend
            assert neighbor["same_log"] is False, backend

            handle_messages_window(_FakeHandler(), session_id="s1", query=f"cursor={neighbor['neighbor']['history_cursor']}", manager=manager, deps=deps)
            status, window = responses.pop()
            assert status == 200, backend
            assert window["jumped_window"] is True, backend
            assert any(event.get("role") == "user" and event.get("text") == f"old {backend}" for event in window["events"]), backend


def test_streaming_search_scans_five_megabytes_with_exact_count(record_property) -> None:
    import time

    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "large-search.jsonl"
        rows = [("user", f"needle row {index} " + "x" * 720) for index in range(7000)]
        _write_search_rows(log_path, rows)
        assert log_path.stat().st_size >= 5 * 1024 * 1024
        session = _session(td, log_path)
        deps, responses, _metrics = _deps(transcript_search_max_line_bytes=4096)
        started = time.perf_counter()
        handle_messages_search(
            _FakeHandler(),
            session_id="s1",
            query="q=needle&limit=200",
            manager=_TailManager(session),
            deps=deps,
        )
        elapsed = time.perf_counter() - started
        record_property("five_mb_search_seconds", elapsed)
        status, body = responses.pop()
        assert status == 200
        assert body["total"] == 7000
        assert len(body["matches"]) == 200
        assert body["truncated"] is True


_ACTIVITY_CALL = {
    "type": "message",
    "message": {"role": "assistant", "content": [
        {"type": "toolCall", "id": "t1", "name": "bash", "arguments": {"command": "git diff --stat"}},
    ]},
}
_ACTIVITY_RESULT = {"type": "message", "message": {"role": "toolResult", "toolCallId": "t1", "content": []}}
_ACTIVITY_THINKING = {"type": "message", "message": {"role": "assistant", "content": [
    {"type": "thinking", "thinking": "inspect the changes"},
]}}
_ACTIVITY_CHAT = {"type": "event_msg", "payload": {"type": "user_message", "message": "hello"}}


@pytest.mark.parametrize("rows,present,expected", [
    ([], False, None),
    ([_ACTIVITY_CHAT], False, None),
    ([_ACTIVITY_CALL], True, {"label": "bash: git diff --stat", "running": True}),
    # A fast tool finishes inside one read window: flip to not-running, never erase.
    ([_ACTIVITY_RESULT], True, {"label": None, "running": False}),
    ([_ACTIVITY_CALL, _ACTIVITY_RESULT], True, {"label": "bash: git diff --stat", "running": False}),
    ([_ACTIVITY_RESULT, _ACTIVITY_CALL], True, {"label": "bash: git diff --stat", "running": True}),
    ([_ACTIVITY_THINKING], True, {"label": "thinking: inspect the changes", "running": False}),
])
def test_live_window_activity_emission(tmp_path, rows, present, expected):
    log_path = tmp_path / "activity-live.jsonl"
    log_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    session = _session(str(tmp_path), log_path)
    deps, _responses, _metrics = _deps()
    records, after = message_routes_module._rollout_log._read_jsonl_records_from_offset(log_path, 0, max_bytes=100_000)
    body = message_routes_module._project_live_record_window(
        records=records, next_after=after, log_path=log_path, after_byte=0,
        source_revision=None, session=session, session_id="s1", manager=_LiveManager(session), deps=deps,
    )
    assert ("activity" in body) is present
    if present:
        assert body["activity"] == expected


@pytest.mark.parametrize("rows,expected", [
    ([], None),
    ([_ACTIVITY_CHAT], None),
    ([_ACTIVITY_CALL], {"label": "bash: git diff --stat", "running": True}),
    ([_ACTIVITY_CALL, _ACTIVITY_RESULT], {"label": "bash: git diff --stat", "running": False}),
    ([_ACTIVITY_THINKING], {"label": "thinking: inspect the changes", "running": False}),
])
def test_tail_and_sse_bootstrap_seed_same_activity(tmp_path, rows, expected):
    log_path = tmp_path / "activity-tail.jsonl"
    log_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    session = _session(str(tmp_path), log_path)
    deps, responses, _metrics = _deps()
    manager = _TailManager(session)
    handle_messages_tail(_FakeHandler(), session_id="s1", query="", manager=manager, deps=deps)
    assert responses[0][0] == 200
    assert responses[0][1]["activity"] == expected
    handler = _SseHandler()
    handler._attach_disconnect_flush()
    handle_messages_live_stream(handler, session_id="s1", query="", manager=manager, deps=deps)
    raw = handler.wfile.getvalue().decode("utf-8")
    payload = json.loads(raw.split("data: ", 1)[1].split("\n", 1)[0])
    assert payload["activity"] == expected
    assert payload["live_cursor"] == responses[0][1]["live_cursor"]


def test_tail_activity_is_bounded_to_the_returned_page(tmp_path):
    log_path = tmp_path / "activity-bounded.jsonl"
    # Old activity is outside the returned 20-message page and cannot seed it.
    rows = [_ACTIVITY_CALL] + [_ACTIVITY_CHAT] * 25
    log_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    session = _session(str(tmp_path), log_path)
    deps, responses, _metrics = _deps()
    handle_messages_tail(_FakeHandler(), session_id="s1", query="limit=20", manager=_TailManager(session), deps=deps)
    assert responses[0][1]["has_older"] is True
    assert responses[0][1]["activity"] is None


def test_tail_activity_does_not_read_appends_past_its_cursor(tmp_path):
    log_path = tmp_path / "activity-append.jsonl"
    log_path.write_text(json.dumps(_ACTIVITY_CALL) + "\n", encoding="utf-8")
    session = _session(str(tmp_path), log_path)
    deps, responses, _metrics = _deps()
    original_read = message_routes_module._rollout_log._read_chat_tail_page_with_activity

    def read_then_append(path, *, limit):
        page = original_read(path, limit=limit)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(_ACTIVITY_RESULT) + "\n")
        return page

    with mock.patch.object(message_routes_module._rollout_log, "_read_chat_tail_page_with_activity", side_effect=read_then_append):
        handle_messages_tail(_FakeHandler(), session_id="s1", query="", manager=_TailManager(session), deps=deps)
    body = responses[0][1]
    assert body["activity"] == {"label": "bash: git diff --stat", "running": True}
    after = decode_message_cursor(body["live_cursor"], kind="live", session=session, secret=_SECRET)
    handle_messages_live(_FakeHandler(), session_id="s1", query=f"cursor={body['live_cursor']}", manager=_LiveManager(session), deps=deps)
    assert responses[1][1]["activity"] == {"label": None, "running": False}
    assert after < log_path.stat().st_size


def test_pending_transcript_seeds_null_activity(tmp_path):
    session = _session(str(tmp_path), None)
    deps, responses, _metrics = _deps()
    manager = _TailManager(session)
    handle_messages_tail(_FakeHandler(), session_id="s1", query="", manager=manager, deps=deps)
    assert responses[0][1]["activity"] is None
    handler = _SseHandler()
    handler._attach_disconnect_flush()
    handle_messages_live_stream(handler, session_id="s1", query="", manager=manager, deps=deps)
    raw = handler.wfile.getvalue().decode("utf-8")
    assert json.loads(raw.split("data: ", 1)[1].split("\n", 1)[0])["activity"] is None


def test_failed_launch_tail_seeds_null_activity():
    deps, responses, _metrics = _deps(launch_attempt_transcript_for_session_id=lambda _sid: {"events": []})
    manager = SimpleNamespace(refresh_session_meta=lambda _sid: None, get_session=lambda _sid: None)
    handle_messages_tail(_FakeHandler(), session_id="failed", query="", manager=manager, deps=deps)
    assert responses[0][1]["activity"] is None


def test_sse_reconnect_without_new_records_preserves_activity(tmp_path):
    log_path = tmp_path / "activity-reconnect.jsonl"
    log_path.write_text(json.dumps(_ACTIVITY_CALL) + "\n", encoding="utf-8")
    session = _session(str(tmp_path), log_path)
    cursor = encode_message_cursor(kind="live", session=session, pos=log_path.stat().st_size, secret=_SECRET)
    deps, _responses, _metrics = _deps()
    handler = _SseHandler()
    handler._attach_disconnect_flush()
    handle_messages_live_stream(handler, session_id="s1", query=f"cursor={cursor}", manager=_TailManager(session), deps=deps)
    raw = handler.wfile.getvalue().decode("utf-8")
    assert "activity" not in json.loads(raw.split("data: ", 1)[1].split("\n", 1)[0])


def test_tail_caches_activity_without_an_additional_log_read(tmp_path):
    log_path = tmp_path / "activity-cached.jsonl"
    log_path.write_text(json.dumps(_ACTIVITY_CALL) + "\n", encoding="utf-8")
    session = _session(str(tmp_path), log_path)
    deps, responses, _metrics = _deps()
    manager = _TailManager(session)
    rollout_log = message_routes_module._rollout_log
    with mock.patch.object(rollout_log, "_read_chat_page_reverse", wraps=rollout_log._read_chat_page_reverse) as reverse_reader, mock.patch.object(
        rollout_log, "_read_jsonl_records_from_offset", side_effect=AssertionError("tail must not re-read its window"),
    ):
        handle_messages_tail(_FakeHandler(), session_id="s1", query="", manager=manager, deps=deps)
        assert responses[-1][1]["activity"] == {"label": "bash: git diff --stat", "running": True}
        # Callers must not be able to mutate the page cache's activity dict.
        responses[-1][1]["activity"]["label"] = "caller mutation"
        handle_messages_tail(_FakeHandler(), session_id="s1", query="", manager=manager, deps=deps)
        assert responses[-1][1]["activity"] == {"label": "bash: git diff --stat", "running": True}
        assert reverse_reader.call_count == 1
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(_ACTIVITY_RESULT) + "\n")
        handle_messages_tail(_FakeHandler(), session_id="s1", query="", manager=manager, deps=deps)
        assert responses[-1][1]["activity"] == {"label": "bash: git diff --stat", "running": False}
        assert reverse_reader.call_count == 2


def test_sse_closes_cleanly_when_control_socket_vanishes_mid_stream(tmp_path):
    log_path = tmp_path / "vanished.jsonl"
    log_path.write_text(json.dumps(_ACTIVITY_CALL) + "\n", encoding="utf-8")
    session = _session(str(tmp_path), log_path)
    deps, _responses, _metrics = _deps(
        message_runtime_snapshot=lambda *_a, **_kw: (_ for _ in ()).throw(ConnectionRefusedError(111, "Connection refused")),
    )
    handler = _SseHandler()
    handle_messages_live_stream(handler, session_id="s1", query="", manager=_TailManager(session), deps=deps)
    assert handler.close_connection is True
