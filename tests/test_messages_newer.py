from __future__ import annotations

import json
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlencode

from codoxear.message_cursor import decode_message_cursor
from codoxear.message_cursor import encode_message_cursor
from codoxear.message_routes import MessageRouteDeps
from codoxear.message_routes import handle_messages_newer
from codoxear.message_routes import handle_messages_tail
from codoxear.message_routes import handle_messages_window
from codoxear.session_model import Session
from pi_rows import as_pi

_json = json
json = SimpleNamespace(dumps=lambda obj, **kwargs: _json.dumps(as_pi(obj), **kwargs), loads=_json.loads)


_SECRET = b"messages-newer-test-secret"


class _Handler:
    def __init__(self) -> None:
        self.unauthorized = False

    def _unauthorized(self) -> None:
        self.unauthorized = True


class _Manager:
    def __init__(self, session: Session | None) -> None:
        self.session = session

    def refresh_session_meta(self, _session_id: str) -> None:
        return None

    def get_session(self, _session_id: str) -> Session | None:
        return self.session

    def _attach_notification_texts(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return events


def _session(tmpdir: str, log_path: Path) -> Session:
    return Session(
        session_id="s1",
        thread_id="thread-1",
        broker_pid=1,
        codex_pid=1,
        agent_backend="pi",
        owned=False,
        start_ts=0.0,
        cwd=tmpdir,
        log_path=log_path,
        sock_path=Path(tmpdir) / "s1.sock",
    )


def _deps(responses: list[tuple[int, dict[str, Any]]], *, require_auth: bool = True) -> MessageRouteDeps:
    def encode_cursor(*, kind: str, session: Session, pos: int) -> str:
        return encode_message_cursor(kind=kind, session=session, pos=pos, secret=_SECRET)

    def decode_cursor(token: str, *, kind: str, session: Session) -> int:
        return decode_message_cursor(token, kind=kind, session=session, secret=_SECRET)

    return MessageRouteDeps(
        require_auth=lambda _handler: require_auth,
        set_auth_cookie=lambda _handler: None,
        json_response=lambda _handler, status, payload: responses.append((status, payload)),
        launch_attempt_transcript_for_session_id=lambda _session_id: None,
        transcript_export_max_bytes=1024 * 1024,
        transcript_search_max_line_bytes=1024 * 1024,
        decode_message_cursor=decode_cursor,
        encode_message_cursor=encode_cursor,
        record_metric=lambda _name, _value: None,
        message_runtime_snapshot=lambda _session_id, _session: ({}, False, 0, None),
    )


def _write_user_events(log_path: Path, messages: list[str]) -> list[int]:
    rows = [
        json.dumps({"type": "event_msg", "payload": {"type": "user_message", "message": message}}) + "\n"
        for message in messages
    ]
    offsets: list[int] = []
    offset = 0
    for row in rows:
        offsets.append(offset)
        offset += len(row.encode("utf-8"))
    log_path.write_text("".join(rows), encoding="utf-8")
    return offsets


def _newer(session: Session, query: str) -> tuple[int, dict[str, Any]]:
    responses: list[tuple[int, dict[str, Any]]] = []
    handle_messages_newer(
        _Handler(),
        session_id=session.session_id,
        query=query,
        manager=_Manager(session),
        deps=_deps(responses),
    )
    assert len(responses) == 1
    return responses[0]


def _history_cursor(session: Session, position: int) -> str:
    return encode_message_cursor(kind="history", session=session, pos=position, secret=_SECRET)


def _tail_event_ids(session: Session) -> list[str]:
    responses: list[tuple[int, dict[str, Any]]] = []
    handle_messages_tail(
        _Handler(),
        session_id=session.session_id,
        query="limit=200",
        manager=_Manager(session),
        deps=_deps(responses),
    )
    assert len(responses) == 1
    _status, body = responses[0]
    return [event["message_id"] for event in body["events"]]


def test_messages_newer_from_mid_log_skips_anchor_and_matches_tail_projection() -> None:
    with TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "session.jsonl"
        messages = [f"message-{index}" for index in range(1, 9)]
        offsets = _write_user_events(log_path, messages)
        session = _session(tmpdir, log_path)
        tail_ids = _tail_event_ids(session)
        assert len(tail_ids) == 8

        status, body = _newer(session, urlencode({"cursor": _history_cursor(session, offsets[3])}))

    assert status == 200
    ids = [event["message_id"] for event in body["events"]]
    # The anchor row (message-4) is skipped exactly once; every later row is
    # returned once, in log order, with no duplicate and no skipped row.
    assert ids == tail_ids[4:]
    assert [event["text"] for event in body["events"]] == [f"message-{index}" for index in range(5, 9)]
    assert len(set(ids)) == len(ids)
    assert body["has_newer"] is False
    assert isinstance(body["live_cursor"], str)
    assert body["transcript_state"] == "bound"
    assert body["thread_id"] == "thread-1"


def test_messages_newer_chunks_forward_without_gap_or_duplicate() -> None:
    # The route clamps limit into [20, 200], so chunking is observable only
    # when the remaining transcript is longer than one clamped page.
    with TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "session.jsonl"
        messages = [f"message-{index}" for index in range(1, 31)]
        offsets = _write_user_events(log_path, messages)
        session = _session(tmpdir, log_path)
        tail_ids = _tail_event_ids(session)

        status, page = _newer(session, urlencode({"cursor": _history_cursor(session, offsets[2]), "limit": 20}))
        assert status == 200
        assert page["has_newer"] is True
        assert page["live_cursor"] is None
        walked: list[dict[str, Any]] = list(page["events"])
        while page["has_newer"]:
            last_cursor = walked[-1]["history_cursor"]
            status, page = _newer(session, urlencode({"cursor": last_cursor, "limit": 3}))
            assert status == 200
            walked.extend(page["events"])

        ids = [event["message_id"] for event in walked]
        assert ids == tail_ids[3:]
        assert len(set(ids)) == len(ids)
        assert page["has_newer"] is False
        assert isinstance(page["live_cursor"], str)


def test_messages_newer_last_page_live_cursor_decodes_to_file_size() -> None:
    with TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "session.jsonl"
        messages = [f"message-{index}" for index in range(1, 9)]
        offsets = _write_user_events(log_path, messages)
        session = _session(tmpdir, log_path)

        status, body = _newer(session, urlencode({"cursor": _history_cursor(session, offsets[3])}))

        assert status == 200
        assert body["has_newer"] is False
        live_cursor = body["live_cursor"]
        assert isinstance(live_cursor, str)
        assert decode_message_cursor(live_cursor, kind="live", session=session, secret=_SECRET) == log_path.stat().st_size


def test_messages_newer_from_final_event_returns_empty_page_with_live_cursor() -> None:
    with TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "session.jsonl"
        messages = [f"message-{index}" for index in range(1, 5)]
        offsets = _write_user_events(log_path, messages)
        session = _session(tmpdir, log_path)

        status, body = _newer(session, urlencode({"cursor": _history_cursor(session, offsets[-1])}))

        assert status == 200
        assert body["events"] == []
        assert body["has_newer"] is False
        live_cursor = body["live_cursor"]
        assert isinstance(live_cursor, str)
        assert decode_message_cursor(live_cursor, kind="live", session=session, secret=_SECRET) == log_path.stat().st_size


def test_messages_newer_requires_cursor() -> None:
    with TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "session.jsonl"
        _write_user_events(log_path, ["only"])
        session = _session(tmpdir, log_path)

        for query in ("", "cursor=", "cursor=%20"):
            status, body = _newer(session, query)

    assert status == 400
    assert body == {"error": "cursor required"}


def test_messages_newer_rejects_invalid_cursor_with_conflict() -> None:
    with TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "session.jsonl"
        _write_user_events(log_path, ["event"])
        session = _session(tmpdir, log_path)

        status, body = _newer(session, "cursor=not-a-signed-cursor")

    assert status == 409
    assert body == {"error": "cursor_invalid"}


def test_messages_newer_rejects_non_integer_limit_with_bad_request() -> None:
    with TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "session.jsonl"
        _write_user_events(log_path, ["event"])
        session = _session(tmpdir, log_path)

        status, body = _newer(session, urlencode({"cursor": _history_cursor(session, 0), "limit": "abc"}))

    assert status == 400
    assert body == {"error": "limit must be an integer"}


def test_messages_newer_clamps_out_of_range_limit_instead_of_erroring() -> None:
    # _parse_bounded_query_int clamps integers into [20, 200]; only
    # non-integer values produce a 400. Pin the clamp so an out-of-range
    # limit can neither error nor leak more than 200 rows.
    with TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "session.jsonl"
        messages = [f"message-{index}" for index in range(1, 206)]
        offsets = _write_user_events(log_path, messages)
        session = _session(tmpdir, log_path)

        status, body = _newer(session, urlencode({"cursor": _history_cursor(session, offsets[0]), "limit": 100000}))

    assert status == 200
    assert len(body["events"]) == 200
    assert body["has_newer"] is True
    assert body["live_cursor"] is None


def test_messages_newer_unknown_session_returns_404() -> None:
    responses: list[tuple[int, dict[str, Any]]] = []
    handle_messages_newer(
        _Handler(),
        session_id="missing",
        query="cursor=whatever",
        manager=_Manager(None),
        deps=_deps(responses),
    )

    assert len(responses) == 1
    status, body = responses[0]
    assert status == 404
    assert body == {"error": "unknown session"}


def test_messages_newer_unauthenticated_short_circuits() -> None:
    handler = _Handler()
    responses: list[tuple[int, dict[str, Any]]] = []
    handle_messages_newer(
        handler,
        session_id="s1",
        query="cursor=whatever",
        manager=_Manager(None),
        deps=_deps(responses, require_auth=False),
    )

    assert handler.unauthorized is True
    assert responses == []


def test_messages_newer_missing_log_returns_transcript_pending() -> None:
    with TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "missing.jsonl"
        session = _session(tmpdir, log_path)

        status, body = _newer(session, urlencode({"cursor": _history_cursor(session, 0)}))

    assert status == 409
    assert body == {"error": "transcript_pending"}


def test_messages_window_live_cursor_flags_whether_the_window_reaches_eof() -> None:
    with TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "session.jsonl"
        messages = [f"message-{index}" for index in range(1, 5)]
        offsets = _write_user_events(log_path, messages)
        session = _session(tmpdir, log_path)

        def window(after: int) -> tuple[int, dict[str, Any]]:
            responses: list[tuple[int, dict[str, Any]]] = []
            handle_messages_window(
                _Handler(),
                session_id=session.session_id,
                query=urlencode({"cursor": _history_cursor(session, offsets[0]), "before": 0, "after": after}),
                manager=_Manager(session),
                deps=_deps(responses),
            )
            assert len(responses) == 1
            return responses[0]

        bounded_status, bounded = window(after=1)
        eof_status, eof = window(after=30)

        assert bounded_status == 200
        assert bounded["has_newer"] is True
        assert bounded["live_cursor"] is None
        assert [event["text"] for event in bounded["events"]] == ["message-1", "message-2"]

        assert eof_status == 200
        assert eof["has_newer"] is False
        live_cursor = eof["live_cursor"]
        assert isinstance(live_cursor, str)
        assert decode_message_cursor(live_cursor, kind="live", session=session, secret=_SECRET) == log_path.stat().st_size


def test_reaching_eof_of_a_rotated_file_does_not_claim_the_live_tail() -> None:
    with TemporaryDirectory() as tmpdir:
        older = Path(tmpdir) / "older.jsonl"
        current = Path(tmpdir) / "current.jsonl"
        _write_user_events(older, ["a1", "a2"])
        _write_user_events(current, ["b1", "b2"])
        session = _session(tmpdir, current)
        cursor_session = Session(
            session_id="s1",
            thread_id="thread-1",
            broker_pid=1,
            codex_pid=1,
            agent_backend="pi",
            owned=False,
            start_ts=0.0,
            cwd=tmpdir,
            log_path=older,
            sock_path=Path(tmpdir) / "s1.sock",
        )
        cursor = encode_message_cursor(kind="history", session=cursor_session, pos=0, secret=_SECRET)
        responses: list[tuple[int, dict[str, Any]]] = []
        deps = _deps(responses)
        deps = MessageRouteDeps(
            **{
                **{field: getattr(deps, field) for field in deps.__dataclass_fields__},
                "decode_message_cursor_target": lambda token, *, kind, session: (
                    older,
                    decode_message_cursor(token, kind=kind, session=cursor_session, secret=_SECRET),
                ),
            }
        )
        handle_messages_newer(
            _Handler(),
            session_id="s1",
            query=urlencode({"cursor": cursor, "limit": "100"}),
            manager=_Manager(session),
            deps=deps,
        )
        status, payload = responses[-1]
        assert status == 200
        # The older file is exhausted, but the conversation continues in the
        # bound file, so this page is not the end of the log and must not mint a
        # live cursor the client would re-base onto a stale file.
        assert payload["has_newer"] is True
        assert payload["live_cursor"] is None
