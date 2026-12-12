from __future__ import annotations

import json
from types import SimpleNamespace
import tempfile
import urllib.parse
from pathlib import Path
from unittest import mock

import codoxear.message_routes as message_routes_module

from codoxear.message_routes import MessageRouteDeps
from codoxear.message_routes import handle_messages_last_user
from codoxear.session_model import Session
from pi_rows import as_pi

_json = json
json = SimpleNamespace(dumps=lambda obj, **kwargs: _json.dumps(as_pi(obj), **kwargs), loads=_json.loads)

RESTATE_SENTINEL = "\u21ba Restating"


class _FakeHandler:
    def _unauthorized(self) -> None:
        pass


class _Manager:
    def __init__(self, session: Session | None) -> None:
        self._session = session

    def refresh_session_meta(self, _sid: str) -> None:
        return None

    def get_session(self, _sid: str) -> Session | None:
        return self._session


def _deps():
    responses: list[tuple[int, dict[str, object]]] = []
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
    return deps, responses


def _session(td: str, log_path: Path | None, backend: str = "pi") -> Session:
    return Session(
        session_id="s1",
        thread_id="thread-1",
        broker_pid=1,
        codex_pid=1,
        agent_backend=backend,
        owned=False,
        start_ts=0.0,
        cwd=td,
        log_path=log_path,
        sock_path=Path(td) / "s1.sock",
    )


def _write_codex_rows(path: Path, rows: list[tuple[str, str]]) -> None:
    """Rows are ("user", text) or ("assistant", text); assistant rows are final answers."""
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


def _call(manager: _Manager, *, query: str = "", session_id: str = "s1") -> tuple[int, dict[str, object]]:
    deps, responses = _deps()
    handle_messages_last_user(_FakeHandler(), session_id=session_id, query=query, manager=manager, deps=deps)
    assert len(responses) == 1
    return responses[0]


def test_returns_newest_human_request_not_the_newest_row() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "session.jsonl"
        _write_codex_rows(log_path, [("user", "old request"), ("assistant", "old answer"), ("user", "new request"), ("assistant", "new answer")])
        status, body = _call(_Manager(_session(td, log_path)))

    assert status == 200
    assert body["message"]["text"] == "new request"
    assert body["message"]["ts"] == 2.0


def test_skip_prefix_quotes_the_original_request_instead_of_a_restate_block() -> None:
    restate = f"{RESTATE_SENTINEL} my last request \u2014 answer with results, not activity.\n\n> new request"
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "session.jsonl"
        _write_codex_rows(log_path, [("user", "new request"), ("assistant", "answer"), ("user", restate)])
        manager = _Manager(_session(td, log_path))

        _status, unskipped = _call(manager)
        query = "skip_prefix=" + urllib.parse.quote(RESTATE_SENTINEL)
        _status, skipped = _call(manager, query=query)

    assert unskipped["message"]["text"] == restate
    assert skipped["message"]["text"] == "new request"


def test_skips_slash_commands_and_keeps_the_request_before_them() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "session.jsonl"
        _write_codex_rows(log_path, [("user", "the real request"), ("assistant", "ok"), ("user", "/model opus")])
        _status, body = _call(_Manager(_session(td, log_path)))

    assert body["message"]["text"] == "the real request"


def test_skips_harness_delivered_user_rows() -> None:
    """A Pi harness delivery is a user-shaped row that is not the user's words."""
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "pi-session.jsonl"
        rows = [
            {"type": "session", "id": "pi-thread", "cwd": td, "timestamp": "2026-01-01T00:00:00Z"},
            {"type": "message", "timestamp": "2026-01-01T00:00:01Z", "message": {"role": "user", "content": [{"type": "text", "text": "typed request"}]}},
            {
                "type": "message",
                "timestamp": "2026-01-01T00:00:02Z",
                "metadata": {"tag": "intercom"},
                "message": {"role": "user", "content": [{"type": "text", "text": "harness delivery"}]},
            },
        ]
        log_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        _status, body = _call(_Manager(_session(td, log_path, backend="pi")))

    assert body["message"]["text"] == "typed request"


def test_missing_log_is_an_empty_answer_not_an_error() -> None:
    with tempfile.TemporaryDirectory() as td:
        status, body = _call(_Manager(_session(td, None)))

    assert status == 200
    assert body["message"] is None
    assert body["scanned_bytes"] == 0


def test_unknown_session_is_404() -> None:
    status, body = _call(_Manager(None), session_id="gone")
    assert status == 404
    assert body == {"error": "unknown session"}


def test_reads_the_previous_log_when_the_newest_has_no_request() -> None:
    """Rotation/resume leave earlier files; the newest bound log is searched first."""
    with tempfile.TemporaryDirectory() as td:
        old_path = Path(td) / "old.jsonl"
        new_path = Path(td) / "new.jsonl"
        _write_codex_rows(old_path, [("user", "request from the rotated log")])
        _write_codex_rows(new_path, [("assistant", "resumed with no new user turn")])
        session = _session(td, new_path)
        deps, responses = _deps()
        with mock.patch.object(
            message_routes_module,
            "_session_log_paths_for_search",
            return_value=[old_path, new_path],
        ):
            handle_messages_last_user(_FakeHandler(), session_id="s1", query="", manager=_Manager(session), deps=deps)
        status, body = responses[0]

    assert status == 200
    assert body["message"]["text"] == "request from the rotated log"


def test_finds_the_request_after_a_long_tool_run() -> None:
    """The request can sit far behind thousands of rows in one agentic turn.

    Counting projected events (the old page budget) reported "no earlier
    request" for exactly the long sessions the restate action exists for: the
    last user row here is ~600 records back, ordinary for a long tool run.
    """
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "pi-session.jsonl"
        rows: list[dict[str, object]] = [
            {"type": "session", "id": "pi-thread", "cwd": td, "timestamp": "2026-01-01T00:00:00Z"},
            {
                "type": "message",
                "timestamp": "2026-01-01T00:00:01Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "the request that opened this turn"}]},
            },
        ]
        for index in range(600):
            rows.append({
                "type": "message",
                "timestamp": "2026-01-01T00:00:02Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "toolCall", "id": f"call-{index}", "name": "bash", "arguments": {"command": "true"}}],
                },
            })
            rows.append({
                "type": "message",
                "timestamp": "2026-01-01T00:00:03Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": f"call-{index}",
                    "content": [{"type": "text", "text": "ok " + "x" * 200}],
                },
            })
        log_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        _status, body = _call(_Manager(_session(td, log_path, backend="pi")))

    assert body["message"]["text"] == "the request that opened this turn"
    # The scan walked the whole tool run (this fixture is ~600 records and
    # >100 KB of rows after the request), not just a bounded event window.
    assert body["scanned_bytes"] > 100_000
