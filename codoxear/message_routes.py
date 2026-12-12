from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping
import errno
import json
import time
import urllib.parse

from . import rollout_log as _rollout_log
from .activity_peek import scan_window_activity
from .message_cursor import MessageCursorError
from .message_cursor import attach_history_cursors as _attach_history_cursors_impl
from .session_log_projection import log_revision
from .pi_log import pi_assistant_is_aborted_turn
from .pi_log import pi_assistant_is_final_turn_end
from .pi_log import pi_assistant_is_terminal_no_visible_response
from .pi_log import pi_assistant_thinking_count
from .pi_log import pi_assistant_tool_invocation_count
from .pi_log import pi_user_text
from .transcript_search import clip_search_match_text as _clip_search_match_text
from .transcript_search import iter_positioned_chat_events_forward as _iter_positioned_chat_events_forward
from .transcript_search import read_chat_window_around as _read_chat_window_around
from .transcript_search import search_chat_logs_bounded as _search_chat_logs_bounded
from .transcript_search import session_log_paths_for_search as _session_log_paths_for_search


JsonResponse = Callable[[Any, int, dict[str, Any]], None]
RouteMatcher = Callable[[str, str, str], str | None]

# Per-poll read bound for the live message stream. Restores the 2 MiB default
# that the pre-extraction server wrapper applied to this exact call path.
LIVE_POLL_READ_MAX_BYTES = 2 * 1024 * 1024

SENT_HISTORY_DEFAULT_LIMIT = 20
SENT_HISTORY_MAX_LIMIT = 100

# Backwards scan budget for the restate source (see handle_messages_last_user).
# The scan is record-based, not page-based: a single agentic turn can append
# thousands of tool rows after the user's request, so counting projected events
# reported "no earlier request" for exactly the long sessions this feature is
# for. The byte cap only bounds a pathological file; a prefilter keeps the JSON
# parse to lines that can hold a user row.
LAST_USER_MAX_SCAN_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class MessageRouteDeps:
    require_auth: Callable[[Any], bool]
    set_auth_cookie: Callable[[Any], None]
    json_response: JsonResponse
    launch_attempt_transcript_for_session_id: Callable[..., dict[str, Any] | None]
    transcript_export_max_bytes: int
    transcript_search_max_line_bytes: int
    decode_message_cursor: Callable[..., int]
    encode_message_cursor: Callable[..., str]
    record_metric: Callable[[str, float], None]
    message_runtime_snapshot: Callable[..., tuple[dict[str, Any], bool, int, Any]]
    decode_message_cursor_target: Callable[..., tuple[Path, int]] | None = None
    rest_closed: Callable[[], bool] = lambda: False


def _parse_bounded_query_int(
    qs: Mapping[str, list[str]],
    name: str,
    *,
    default: int,
    min_value: int,
    max_value: int,
) -> tuple[int, str | None]:
    values = qs.get(name)
    if not values:
        return default, None
    try:
        value = int(values[0])
    except (TypeError, ValueError):
        return default, f"{name} must be an integer"
    return max(min_value, min(max_value, value)), None


def _message_transcript_identity(session: Any) -> dict[str, Any]:
    log_path = session.log_path
    if log_path is None or (not log_path.exists()):
        return {
            "transcript_state": "pending_bind",
            "thread_id": None,
            "log_path": None,
        }
    return {
        "transcript_state": "bound",
        "thread_id": session.thread_id,
        "log_path": str(log_path),
    }


def _read_chat_export_events(log_path: Path, *, max_bytes: int) -> list[dict[str, Any]]:
    size = int(log_path.stat().st_size)
    limit = max(1, int(max_bytes))
    if size > limit:
        raise ValueError(f"transcript log is too large to export ({size} bytes > {limit} bytes)")
    records, _next_after = _rollout_log._read_jsonl_records_from_offset(log_path, 0, max_bytes=max(size, 1))
    return _rollout_log._extract_positioned_chat_events(records)


def _search_launch_payload_events(payload: dict[str, Any], query: str, *, limit: int, text_max: int) -> tuple[int, list[dict[str, Any]]]:
    needle = query.strip().casefold()
    if not needle:
        return 0, []
    matches: list[dict[str, Any]] = []
    count = 0
    raw_events = payload.get("events")
    events = raw_events if isinstance(raw_events, list) else []
    for event in events:
        if not isinstance(event, dict):
            continue
        text = event.get("text")
        if not isinstance(text, str) or needle not in text.casefold():
            continue
        count += 1
        if len(matches) >= max(0, int(limit)):
            continue
        item = dict(event)
        clipped = _clip_search_match_text([{"text": text}], text_max, query=query)[0]
        item["text"] = clipped.get("text", text)
        item["text_truncated"] = bool(clipped.get("text_truncated"))
        matches.append(item)
    return count, matches


def _launch_payload_for_missing_session(
    deps: MessageRouteDeps,
    session_id: str,
    *,
    max_bytes: int | None = None,
) -> dict[str, Any] | None:
    if max_bytes is None:
        return deps.launch_attempt_transcript_for_session_id(session_id)
    try:
        return deps.launch_attempt_transcript_for_session_id(session_id, max_bytes=max_bytes)
    except TypeError:
        return deps.launch_attempt_transcript_for_session_id(session_id)


def _launch_payload_cursor_session(payload: dict[str, Any]) -> Any:
    log_path_raw = payload.get("log_path")
    log_path = Path(log_path_raw) if isinstance(log_path_raw, str) and log_path_raw else None
    thread_id = payload.get("thread_id") if isinstance(payload.get("thread_id"), str) else None
    if not thread_id:
        thread_id = payload.get("session_id") if isinstance(payload.get("session_id"), str) else ""
    return SimpleNamespace(thread_id=thread_id, log_path=log_path)


def _public_launch_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in payload.items() if k != "_history_before_byte"}


def _launch_payload_history_before_byte(payload: dict[str, Any]) -> int | None:
    if not payload.get("has_older"):
        return None
    before_byte = payload.get("_history_before_byte")
    if isinstance(before_byte, bool) or not isinstance(before_byte, int) or before_byte <= 0:
        return None
    return before_byte


def _launch_payload_history_cursor(payload: dict[str, Any], *, encode_cursor: Callable[..., str]) -> str | None:
    before_byte = _launch_payload_history_before_byte(payload)
    if before_byte is None:
        return None
    return encode_cursor(kind="history", session=_launch_payload_cursor_session(payload), pos=before_byte)


def _launch_payload_response_base(payload: dict[str, Any], *, encode_cursor: Callable[..., str]) -> dict[str, Any]:
    out = _public_launch_payload(payload)
    history_cursor = _launch_payload_history_cursor(payload, encode_cursor=encode_cursor)
    if "history_cursor" in payload or history_cursor is not None:
        out["history_cursor"] = history_cursor
    return out


def _event_has_history_cursor_source(event: Any) -> bool:
    if not isinstance(event, dict):
        return False
    cursor = event.get("history_cursor")
    if isinstance(cursor, str) and cursor:
        return True
    before_byte = event.get("_before_byte")
    return not isinstance(before_byte, bool) and isinstance(before_byte, int) and before_byte >= 0


def _launch_payload_events_with_cursors(payload: dict[str, Any], *, encode_cursor: Callable[..., str]) -> list[dict[str, Any]]:
    raw_events = payload.get("events")
    events = list(raw_events) if isinstance(raw_events, list) else []
    before_byte = _launch_payload_history_before_byte(payload)
    if before_byte is not None and events and not any(_event_has_history_cursor_source(event) for event in events):
        boundary_index = next(
            (idx for idx, event in enumerate(events) if isinstance(event, dict) and event.get("codoxear_lifecycle")),
            len(events) - 1,
        )
        event = events[boundary_index]
        if isinstance(event, dict):
            boundary_event = dict(event)
            boundary_event["_before_byte"] = before_byte
            events[boundary_index] = boundary_event
    return _attach_history_cursors_impl(events, session=_launch_payload_cursor_session(payload), encode_cursor=encode_cursor)


def _attach_search_load_cursors(
    matches: list[dict[str, Any]],
    *,
    session: Any,
    encode_cursor: Callable[..., str],
    query: str = "",
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for match in matches:
        if not isinstance(match, dict):
            continue
        item = dict(match)
        log_path = item.pop("_log_path", None)
        cursor_session = session
        if isinstance(log_path, str) and log_path:
            cursor_session = SimpleNamespace(thread_id=session.thread_id, log_path=Path(log_path))
        before_byte = item.get("_before_byte")
        if isinstance(before_byte, bool):
            before_byte = None
        if isinstance(before_byte, int) and before_byte >= 0:
            cursor = encode_cursor(kind="history", session=cursor_session, pos=before_byte)
            item["history_cursor"] = cursor
            item["before_byte"] = cursor
            if not isinstance(item.get("message_id"), str) or not item["message_id"]:
                item["message_id"] = f"byte-{before_byte}-{item.get('role', 'message')}"
        after_byte = item.pop("_after_byte", None)
        if isinstance(after_byte, bool):
            after_byte = None
        if isinstance(after_byte, int) and after_byte > 0:
            item["load_cursor"] = encode_cursor(kind="history", session=cursor_session, pos=after_byte)
        text = item.get("text")
        if isinstance(text, str):
            snippet = _clip_search_match_text([{"text": text}], 60, query=query)[0].get("text", text)
            item["snippet"] = snippet
        out.append(item)
    return out


def _launch_payload_existing_log_path(payload: dict[str, Any]) -> Path | None:
    raw = payload.get("log_path")
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw)
    return path if path.exists() else None


def _search_launch_payload_lifecycle_events(
    payload: dict[str, Any],
    query: str,
    *,
    limit: int,
    text_max: int,
    encode_cursor: Callable[..., str],
) -> tuple[int, list[dict[str, Any]]]:
    raw_events = payload.get("events")
    events = raw_events if isinstance(raw_events, list) else []
    lifecycle_events = [
        event
        for event in events
        if isinstance(event, dict) and isinstance(event.get("codoxear_lifecycle"), str)
    ]
    if not lifecycle_events:
        return 0, []
    payload_with_cursors = {
        **payload,
        "events": _launch_payload_events_with_cursors({**payload, "events": lifecycle_events}, encode_cursor=encode_cursor),
    }
    return _search_launch_payload_events(payload_with_cursors, query, limit=limit, text_max=text_max)


def _merge_log_and_lifecycle_search_matches(
    *,
    log_match_count: int,
    log_matches: list[dict[str, Any]],
    log_match_count_truncated: bool,
    lifecycle_match_count: int,
    lifecycle_matches: list[dict[str, Any]],
    limit: int,
    order: str,
    count_max: int | None,
) -> tuple[int, list[dict[str, Any]], bool]:
    max_matches = max(0, int(limit))
    match_count = int(log_match_count)
    match_count_truncated = bool(log_match_count_truncated)
    matches = list(log_matches)
    if lifecycle_match_count <= 0:
        return match_count, matches, match_count_truncated

    lifecycle_count_to_add = int(lifecycle_match_count)
    if count_max is not None:
        remaining_count = max(0, int(count_max) - match_count)
        if remaining_count <= 0:
            return match_count, matches, True
        if lifecycle_count_to_add > remaining_count:
            lifecycle_count_to_add = remaining_count
            match_count_truncated = True
    match_count += lifecycle_count_to_add

    if max_matches <= 0:
        return match_count, [], match_count_truncated
    lifecycle_matches = lifecycle_matches[:lifecycle_count_to_add]
    if order == "latest":
        return match_count, (matches + lifecycle_matches)[-max_matches:], match_count_truncated
    remaining_slots = max(0, max_matches - len(matches))
    if remaining_slots > 0:
        matches.extend(lifecycle_matches[:remaining_slots])
    return match_count, matches, match_count_truncated


def _decode_cursor_target(deps: MessageRouteDeps, token: str, *, kind: str, session: Any) -> tuple[Path | None, int]:
    if deps.decode_message_cursor_target is not None:
        return deps.decode_message_cursor_target(token, kind=kind, session=session)
    return session.log_path, deps.decode_message_cursor(token, kind=kind, session=session)


def _same_log_file(a: Path | None, b: Path | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a == b


def _cursor_session_from_path(session: Any, log_path: Path) -> Any:
    """Build a cursor-encoding session from the session's thread_id and the
    log_path where events were actually read. After a broker re-bind, the
    session's log_path may differ from the cursor's embedded log_path.
    New cursors must point to the file the events came from."""
    return SimpleNamespace(thread_id=session.thread_id, log_path=log_path)


def _next_jsonl_record_byte(log_path: Path, record_start: int) -> int:
    with log_path.open("rb") as stream:
        stream.seek(max(0, int(record_start)))
        stream.readline()
        return int(stream.tell())


def _search_result_fields(
    query: str,
    match_count: int,
    match_count_truncated: bool,
    matches: list[dict[str, Any]],
) -> dict[str, Any]:
    count = max(0, int(match_count))
    return {
        "query": query.strip(),
        "match_count": count,
        "match_count_truncated": bool(match_count_truncated),
        "total": count,
        "matches": matches,
        "truncated": bool(match_count_truncated or count > len(matches)),
    }


def _sse_write_event(handler: Any, event_name: str, payload: Mapping[str, Any]) -> None:
    """Write one unbuffered SSE event and surface disconnects to the caller."""
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    handler.wfile.write(f"event: {event_name}\ndata: {body}\n\n".encode("utf-8"))
    handler.wfile.flush()


def _pi_live_turn_state(objs: list[dict[str, Any]]) -> tuple[list[str], bool]:
    """Return Pi turn boundaries in log order plus non-boundary work activity.

    The legacy aggregate flags cannot distinguish ``end → start`` from
    ``start → end`` in a single live window.  Pi tool/thinking rows also prove
    that a turn remains open even while a stale broker snapshot reports idle.
    """
    boundaries: list[str] = []
    activity = False
    for obj in objs:
        if obj.get("type") == "custom_message":
            boundaries.append("start")
            activity = True
            continue
        if obj.get("type") != "message":
            continue
        if pi_user_text(obj):
            boundaries.append("start")
            activity = True
            continue
        if pi_assistant_is_aborted_turn(obj):
            boundaries.append("aborted")
            continue
        if pi_assistant_is_final_turn_end(obj) or pi_assistant_is_terminal_no_visible_response(obj):
            boundaries.append("end")
            continue
        if pi_assistant_thinking_count(obj) > 0 or pi_assistant_tool_invocation_count(obj) > 0:
            activity = True
    return boundaries, activity


def _project_live_record_window(
    *,
    records: list[Any],
    next_after: int,
    log_path: Path,
    after_byte: int,
    source_revision: tuple[int, int, int, int] | None,
    session: Any,
    session_id: str,
    manager: Any,
    deps: MessageRouteDeps,
) -> dict[str, Any]:
    """Project one positioned JSONL window into the common live payload.

    Polling and SSE share this entire semantic boundary: backend carry state,
    cross-window turn context, ordered registry commitment, notification and
    cursor decoration, and the public runtime snapshot. Transport framing and
    lifecycle remain with their handlers.
    """
    objs = [record.obj for record in records]
    had_activity, activity = scan_window_activity(objs)
    initial_cc_pending = (
        _rollout_log._cc_pending_tool_ids_before(log_path, after_byte)
        if records and after_byte > 0 and _rollout_log._records_contain_claude_code_rows(records)
        else set()
    )
    events, meta_delta, flags, _diag = _rollout_log._extract_chat_events(
        objs,
        initial_cc_pending_tool_ids=initial_cc_pending,
    )
    token_update = _rollout_log._extract_token_observation(objs)
    pi_turn_boundaries, pi_turn_activity = _pi_live_turn_state(objs)
    prior_user_byte, prior_turn_has_assistant = (
        _rollout_log._prior_open_turn_context(log_path, after_byte) if records and after_byte > 0 else (None, False)
    )
    events = _rollout_log._extract_positioned_chat_events(
        records,
        initial_cc_pending_tool_ids=initial_cc_pending,
        prior_user_byte=prior_user_byte,
        prior_turn_has_assistant=prior_turn_has_assistant,
        log_path=log_path,
    )
    if objs:
        if source_revision is not None:
            manager.mark_log_delta(
                session_id,
                objs=objs,
                start_off=after_byte,
                new_off=next_after,
                expected_log_path=log_path,
                revision=source_revision,
            )
    events = manager._attach_notification_texts(events)
    events = _attach_history_cursors_impl(events, session=session, encode_cursor=deps.encode_message_cursor)
    _state, busy_val, queue_val, token_val = deps.message_runtime_snapshot(
        session_id,
        session,
        token_update=token_update,
    )
    return {
        **_message_transcript_identity(session),
        "live_cursor": deps.encode_message_cursor(kind="live", session=session, pos=next_after),
        "events": events,
        "meta_delta": meta_delta,
        "turn_start": bool(flags.get("turn_start")),
        "turn_end": bool(flags.get("turn_end")),
        "turn_aborted": bool(flags.get("turn_aborted")),
        "turn_boundaries": pi_turn_boundaries,
        "turn_activity": pi_turn_activity,
        **({"activity": activity} if had_activity else {}),
        "busy": bool(busy_val),
        "queue_len": int(queue_val),
        "token": token_val,
    }


def handle_messages_live_stream(handler: Any, *, session_id: str, query: str, manager: Any, deps: MessageRouteDeps) -> None:
    """Stream transcript deltas for one session over a persistent SSE response."""
    if not deps.require_auth(handler):
        handler._unauthorized()
        return
    manager.refresh_session_meta(session_id)
    session = manager.get_session(session_id)
    if not session:
        # Failed launch rows have a finite transcript. Reuse their live shape and
        # let EventSource report a completed stream rather than spinning forever.
        launch_payload = _launch_payload_for_missing_session(deps, session_id)
        if launch_payload is None:
            deps.json_response(handler, 404, {"error": "unknown session"})
            return
        payload = {
            **_launch_payload_response_base(launch_payload, encode_cursor=deps.encode_message_cursor),
            "live_cursor": None,
            "events": _launch_payload_events_with_cursors(launch_payload, encode_cursor=deps.encode_message_cursor),
            "meta_delta": {"thinking": 0, "thinking_tokens": 0, "tool": 0, "system": 0},
            "turn_start": False,
            "turn_end": True,
            "turn_aborted": False,
            "activity": None,
            "busy": False,
            "queue_len": 0,
            "token": None,
        }
        handler.send_response(200)
        if getattr(handler, "_codoxear_refresh_auth_cookie", False):
            deps.set_auth_cookie(handler)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "keep-alive")
        handler.send_header("X-Accel-Buffering", "no")
        handler.end_headers()
        _sse_write_event(handler, "message", payload)
        return

    qs = urllib.parse.parse_qs(query)
    cursor_q = qs.get("cursor")
    log_path = session.log_path
    offset: int | None = None
    if cursor_q and cursor_q[0].strip():
        if log_path is None or not log_path.exists():
            deps.json_response(handler, 409, {"error": "transcript_pending"})
            return
        try:
            offset = deps.decode_message_cursor(cursor_q[0], kind="live", session=session)
        except MessageCursorError as exc:
            deps.json_response(handler, 409, {"error": str(exc)})
            return

    handler.send_response(200)
    if getattr(handler, "_codoxear_refresh_auth_cookie", False):
        deps.set_auth_cookie(handler)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "keep-alive")
    handler.send_header("X-Accel-Buffering", "no")
    handler.end_headers()

    last_status: tuple[bool, int, Any] | None = None
    watched_log_path = log_path
    next_meta_refresh = time.monotonic() + 1.0
    last_emit = time.monotonic()
    heartbeat_interval = 25.0
    try:
        while True:
            if deps.rest_closed():
                handler.close_connection = True
                return
            now = time.monotonic()
            if now >= next_meta_refresh:
                manager.refresh_session_meta(session_id)
                next_meta_refresh = now + 1.0
            session = manager.get_session(session_id) or session
            current_path = session.log_path
            if current_path != watched_log_path:
                watched_log_path = current_path
                offset = None
            records: list[Any] = []
            payload: dict[str, Any] | None = None
            next_after = offset
            if current_path is not None and current_path.exists():
                try:
                    size = int(current_path.stat().st_size)
                except OSError:
                    size = 0
                if offset is None or (next_after is not None and size < next_after):
                    # No cursor means this is the first connection: send the
                    # same bounded tail a normal session open receives.
                    if offset is None:
                        events, before_byte, next_after, has_older, activity = _rollout_log._read_chat_tail_page_with_activity(current_path, limit=80)
                        events = manager._attach_notification_texts(events)
                        events = _attach_history_cursors_impl(events, session=session, encode_cursor=deps.encode_message_cursor)
                        _state, busy_val, queue_val, token_val = deps.message_runtime_snapshot(session_id, session)
                        payload = {
                            "transcript_state": "bound",
                            "thread_id": session.thread_id,
                            "log_path": str(current_path),
                            "live_cursor": deps.encode_message_cursor(kind="live", session=session, pos=next_after),
                            "events": events,
                            "has_older": bool(has_older),
                            "activity": activity,
                            "history_cursor": deps.encode_message_cursor(kind="history", session=session, pos=before_byte) if has_older and before_byte > 0 else None,
                            "meta_delta": {"thinking": 0, "thinking_tokens": 0, "tool": 0, "system": 0},
                            "turn_start": False,
                            "turn_end": False,
                            "turn_aborted": False,
                            "busy": bool(busy_val),
                            "queue_len": int(queue_val),
                            "token": token_val,
                        }
                        offset = next_after
                    else:
                        offset = 0
                        next_after = 0
                elif next_after is not None and size > next_after:
                    source_revision = log_revision(current_path)
                    records, next_after = _rollout_log._read_jsonl_records_from_offset(
                        current_path,
                        next_after,
                        max_bytes=LIVE_POLL_READ_MAX_BYTES,
                    )
                    if records:
                        payload = _project_live_record_window(
                            records=records,
                            next_after=next_after,
                            log_path=current_path,
                            after_byte=offset,
                            source_revision=source_revision,
                            session=session,
                            session_id=session_id,
                            manager=manager,
                            deps=deps,
                        )
                        offset = next_after
                    else:
                        payload = None
                else:
                    payload = None
            else:
                offset = None if current_path is None else offset
                payload = None

            if payload is not None:
                status = (bool(payload.get("busy")), int(payload.get("queue_len", 0)), payload.get("token"))
                last_status = status
                _sse_write_event(handler, "message", payload)
                last_emit = time.monotonic()
            else:
                if last_status is None:
                    _state, busy_val, queue_val, token_val = deps.message_runtime_snapshot(session_id, session)
                    last_status = (bool(busy_val), int(queue_val), token_val)
                    _sse_write_event(handler, "message", {
                        **_message_transcript_identity(session),
                        "events": [],
                        **({"activity": None} if offset is None else {}),
                        "live_cursor": deps.encode_message_cursor(kind="live", session=session, pos=offset) if offset is not None and session.log_path else None,
                        "busy": last_status[0],
                        "queue_len": last_status[1],
                        "token": last_status[2],
                    })
                    last_emit = time.monotonic()
                elif last_emit and time.monotonic() - last_emit >= heartbeat_interval:
                    _sse_write_event(handler, "heartbeat", {})
                    last_emit = time.monotonic()
            time.sleep(0.15)
    except (KeyError, ConnectionRefusedError, FileNotFoundError):
        # The session or its control socket vanished while the stream was open
        # (delete or host crash). Close cleanly so EventSource falls back or
        # reconnects without dumping a traceback to the server log.
        handler.close_connection = True
        return
    except Exception as exc:
        if not _is_disconnect_for_handler(handler, exc):
            raise


def _is_disconnect_for_handler(handler: Any, exc: BaseException) -> bool:
    del handler
    if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
        return True
    return isinstance(exc, OSError) and getattr(exc, "errno", None) in {errno.EPIPE, errno.ECONNRESET, errno.ECONNABORTED}

def handle_messages_get_route(
    handler: Any,
    *,
    path: str,
    query: str,
    manager: Any,
    deps: MessageRouteDeps,
    match_session_route: RouteMatcher,
) -> bool:
    # Public transcript search lives directly under the session.  Keep the
    # legacy /messages/search route as a compatibility alias.
    session_id = match_session_route(path, "search")
    if session_id is not None:
        handle_messages_search(handler, session_id=session_id, query=query, manager=manager, deps=deps)
        return True
    session_id = match_session_route(path, "sent-history")
    if session_id is not None:
        handle_sent_history(handler, session_id=session_id, query=query, manager=manager, deps=deps)
        return True
    for route_name, route_handler in MESSAGE_GET_ROUTES:
        session_id = match_session_route(path, "messages", route_name)
        if session_id is None:
            continue
        route_handler(handler, session_id=session_id, query=query, manager=manager, deps=deps)
        return True
    return False


def handle_sent_history(handler: Any, *, session_id: str, query: str, manager: Any, deps: MessageRouteDeps) -> None:
    """Newest-first prompts this session was asked to send, from the write-ahead send journal.

    Served from the journal alone, so a send the backend never logged stays
    recoverable, and a session that is no longer live still answers.
    """
    if not deps.require_auth(handler):
        handler._unauthorized()
        return
    qs = urllib.parse.parse_qs(query)
    limit, limit_error = _parse_bounded_query_int(
        qs, "limit", default=SENT_HISTORY_DEFAULT_LIMIT, min_value=1, max_value=SENT_HISTORY_MAX_LIMIT
    )
    if limit_error is not None:
        deps.json_response(handler, 400, {"error": limit_error})
        return
    cursor = (qs.get("cursor") or [""])[0] or None
    try:
        entries, next_cursor = manager.sent_history(session_id, cursor=cursor, limit=limit)
    except ValueError as e:
        deps.json_response(handler, 400, {"error": str(e)})
        return
    deps.json_response(handler, 200, {"entries": [entry.to_json() for entry in entries], "next_cursor": next_cursor})


def handle_messages_export(handler: Any, *, session_id: str, query: str = "", manager: Any, deps: MessageRouteDeps) -> None:
    if not deps.require_auth(handler):
        handler._unauthorized()
        return
    manager.refresh_session_meta(session_id)
    s = manager.get_session(session_id)
    if not s:
        launch_payload = _launch_payload_for_missing_session(
            deps,
            session_id,
            max_bytes=deps.transcript_export_max_bytes,
        )
        if launch_payload is not None:
            log_path_raw = launch_payload.get("log_path")
            if isinstance(log_path_raw, str) and log_path_raw:
                log_path = Path(log_path_raw)
                if log_path.exists():
                    size = int(log_path.stat().st_size)
                    limit = max(1, int(deps.transcript_export_max_bytes))
                    if size > limit:
                        deps.json_response(
                            handler,
                            413,
                            {
                                "error": f"transcript log is too large to export ({size} bytes > {limit} bytes)",
                                "max_bytes": limit,
                            },
                        )
                        return
            raw_events = launch_payload.get("events")
            events = raw_events if isinstance(raw_events, list) else []
            deps.json_response(handler, 200, {**_launch_payload_response_base(launch_payload, encode_cursor=deps.encode_message_cursor), "events": events, "event_count": len(events)})
            return
        deps.json_response(handler, 404, {"error": "unknown session"})
        return
    transcript = _message_transcript_identity(s)
    if s.log_path is None or (not s.log_path.exists()):
        deps.json_response(handler, 200, {**transcript, "events": [], "event_count": 0})
        return
    try:
        events = _read_chat_export_events(s.log_path, max_bytes=deps.transcript_export_max_bytes)
    except ValueError as e:
        deps.json_response(handler, 413, {"error": str(e), "max_bytes": int(deps.transcript_export_max_bytes)})
        return
    events = manager._attach_notification_texts(events)
    deps.json_response(handler, 200, {**transcript, "events": events, "event_count": len(events)})


def handle_messages_search(handler: Any, *, session_id: str, query: str, manager: Any, deps: MessageRouteDeps) -> None:
    if not deps.require_auth(handler):
        handler._unauthorized()
        return
    manager.refresh_session_meta(session_id)
    s = manager.get_session(session_id)
    qs = urllib.parse.parse_qs(query)
    search_query = (qs.get("q") or [""])[0]
    role = (qs.get("role") or [""])[0]
    if role not in {"", "user", "assistant"}:
        deps.json_response(handler, 400, {"error": "role must be user or assistant"})
        return
    role_filter = role or None
    # User-message navigation needs position metadata without a text query.
    # Reserve q=* only when a role filter is present; ordinary search keeps '*'
    # as a literal substring.
    match_all = bool(role_filter and search_query.strip() == "*")
    direction = (qs.get("direction") or [""])[0]
    if direction not in {"", "previous", "next"}:
        deps.json_response(handler, 400, {"error": "direction must be previous or next"})
        return
    anchor_q = qs.get("anchor")
    match_limit, limit_error = _parse_bounded_query_int(qs, "limit", default=20, min_value=0, max_value=200)
    if limit_error is not None:
        deps.json_response(handler, 400, {"error": limit_error})
        return
    text_max, text_max_error = _parse_bounded_query_int(qs, "text_max", default=0, min_value=0, max_value=4096)
    if text_max_error is not None:
        deps.json_response(handler, 400, {"error": text_max_error})
        return
    count_max, count_max_error = _parse_bounded_query_int(qs, "count_max", default=0, min_value=0, max_value=100000)
    if count_max_error is not None:
        deps.json_response(handler, 400, {"error": count_max_error})
        return
    order = (qs.get("order") or ["first"])[0]
    if order not in {"first", "latest"}:
        deps.json_response(handler, 400, {"error": "order must be first or latest"})
        return
    if count_max > 0 and order == "latest":
        deps.json_response(handler, 400, {"error": "count_max is only supported with order=first"})
        return
    before_byte: int | None = None
    after_byte = 0
    before_q = qs.get("before")

    if not s:
        launch_payload = _launch_payload_for_missing_session(deps, session_id)
        if launch_payload is not None:
            if not isinstance(search_query, str) or (not search_query.strip() and not match_all):
                fields = _search_result_fields("", 0, False, [])
                deps.json_response(handler, 200, {**_launch_payload_response_base(launch_payload, encode_cursor=deps.encode_message_cursor), **fields})
                return
            log_path = _launch_payload_existing_log_path(launch_payload)
            if log_path is not None:
                cursor_session = _launch_payload_cursor_session(launch_payload)
                if before_q is not None and before_q and before_q[0].strip():
                    try:
                        before_byte = deps.decode_message_cursor(before_q[0], kind="history", session=cursor_session)
                    except MessageCursorError as e:
                        deps.json_response(handler, 409, {"error": str(e)})
                        return
                if anchor_q is not None and anchor_q and anchor_q[0].strip():
                    try:
                        anchor_byte = deps.decode_message_cursor(anchor_q[0], kind="history", session=cursor_session)
                    except MessageCursorError as e:
                        deps.json_response(handler, 409, {"error": str(e)})
                        return
                    if direction == "previous":
                        before_byte = anchor_byte
                        order = "latest"
                    elif direction == "next":
                        after_byte = _next_jsonl_record_byte(log_path, anchor_byte)
                        order = "first"
                match_count, matches, match_count_truncated = _search_chat_logs_bounded(
                    _session_log_paths_for_search(
                        log_path,
                        agent_backend=launch_payload.get("agent_backend") if isinstance(launch_payload.get("agent_backend"), str) else None,
                        session_id=cursor_session.thread_id,
                    ),
                    search_query,
                    limit=match_limit,
                    max_line_bytes=deps.transcript_search_max_line_bytes,
                    before_byte=before_byte,
                    after_byte=after_byte,
                    order=order,
                    count_limit=count_max if count_max > 0 else None,
                    role=role_filter,
                    match_all=match_all,
                )
                matches = _attach_search_load_cursors(matches, session=cursor_session, encode_cursor=deps.encode_message_cursor, query=search_query)
                if before_byte is None:
                    lifecycle_count, lifecycle_matches = _search_launch_payload_lifecycle_events(
                        launch_payload,
                        search_query,
                        limit=match_limit,
                        text_max=0,
                        encode_cursor=deps.encode_message_cursor,
                    )
                    match_count, matches, match_count_truncated = _merge_log_and_lifecycle_search_matches(
                        log_match_count=match_count,
                        log_matches=matches,
                        log_match_count_truncated=match_count_truncated,
                        lifecycle_match_count=lifecycle_count,
                        lifecycle_matches=lifecycle_matches,
                        limit=match_limit,
                        order=order,
                        count_max=count_max if count_max > 0 else None,
                    )
                matches = manager._attach_notification_texts(matches)
                matches = _clip_search_match_text(matches, text_max, query=search_query)
                deps.json_response(
                    handler,
                    200,
                    {
                        **_launch_payload_response_base(launch_payload, encode_cursor=deps.encode_message_cursor),
                        **_search_result_fields(search_query, match_count, match_count_truncated, matches),
                    },
                )
                return
            payload_with_cursors = {
                **launch_payload,
                "events": _launch_payload_events_with_cursors(launch_payload, encode_cursor=deps.encode_message_cursor),
            }
            match_count, matches = _search_launch_payload_events(
                payload_with_cursors,
                search_query,
                limit=match_limit,
                text_max=text_max,
            )
            if order == "latest":
                matches = list(reversed(matches))
            deps.json_response(
                handler,
                200,
                {
                    **_launch_payload_response_base(launch_payload, encode_cursor=deps.encode_message_cursor),
                    **_search_result_fields(search_query, match_count, False, matches),
                },
            )
            return
        deps.json_response(handler, 404, {"error": "unknown session"})
        return

    if before_q is not None and before_q and before_q[0].strip():
        try:
            before_byte = deps.decode_message_cursor(before_q[0], kind="history", session=s)
        except MessageCursorError as e:
            deps.json_response(handler, 409, {"error": str(e)})
            return
    if anchor_q is not None and anchor_q and anchor_q[0].strip():
        try:
            anchor_byte = deps.decode_message_cursor(anchor_q[0], kind="history", session=s)
        except MessageCursorError as e:
            deps.json_response(handler, 409, {"error": str(e)})
            return
        if direction == "previous":
            before_byte = anchor_byte
            order = "latest"
        elif direction == "next":
            after_byte = _next_jsonl_record_byte(s.log_path, anchor_byte) if s.log_path and s.log_path.exists() else anchor_byte
            order = "first"
    transcript = _message_transcript_identity(s)
    if not isinstance(search_query, str) or (not search_query.strip() and not match_all):
        deps.json_response(handler, 200, {**transcript, **_search_result_fields("", 0, False, [])})
        return
    if s.log_path is None or (not s.log_path.exists()):
        deps.json_response(handler, 200, {**transcript, **_search_result_fields(search_query, 0, False, [])})
        return
    match_count, matches, match_count_truncated = _search_chat_logs_bounded(
        _session_log_paths_for_search(s.log_path, agent_backend=s.agent_backend, session_id=s.thread_id),
        search_query,
        limit=match_limit,
        max_line_bytes=deps.transcript_search_max_line_bytes,
        before_byte=before_byte,
        after_byte=after_byte,
        order=order,
        count_limit=count_max if count_max > 0 else None,
        role=role_filter,
        match_all=match_all,
    )
    matches = _attach_search_load_cursors(matches, session=s, encode_cursor=deps.encode_message_cursor, query=search_query)
    matches = manager._attach_notification_texts(matches)
    matches = _clip_search_match_text(matches, text_max, query=search_query)
    deps.json_response(handler, 200, {**transcript, **_search_result_fields(search_query, match_count, match_count_truncated, matches)})


def _same_log_path(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return left.absolute() == right.absolute()


def handle_messages_neighbor(handler: Any, *, session_id: str, query: str, manager: Any, deps: MessageRouteDeps) -> None:
    """Resolve exactly one positional user-message neighbor.

    This endpoint deliberately has no text query, ordering mode, or count
    semantics.  The cursor identifies the rendered anchor; the bounded search
    only scans the files on the requested side of that anchor.
    """
    if not deps.require_auth(handler):
        handler._unauthorized()
        return
    manager.refresh_session_meta(session_id)
    session = manager.get_session(session_id)
    launch_payload = None if session is not None else _launch_payload_for_missing_session(deps, session_id)
    if session is None and launch_payload is None:
        deps.json_response(handler, 404, {"error": "unknown session"})
        return
    qs = urllib.parse.parse_qs(query)
    role = (qs.get("role") or ["user"])[0]
    direction = (qs.get("direction") or [""])[0]
    cursor_values = qs.get("cursor")
    if role != "user":
        deps.json_response(handler, 400, {"error": "role must be user"})
        return
    if direction not in {"previous", "next"}:
        deps.json_response(handler, 400, {"error": "direction must be previous or next"})
        return
    if not cursor_values or not cursor_values[0].strip():
        deps.json_response(handler, 400, {"error": "cursor required"})
        return
    if session is not None:
        scan_session: Any = session
        agent_backend = session.agent_backend
        current_log = session.log_path if session.log_path is not None and session.log_path.exists() else None
    else:
        scan_session = _launch_payload_cursor_session(launch_payload)
        agent_backend = launch_payload.get("agent_backend") if isinstance(launch_payload.get("agent_backend"), str) else None
        current_log = _launch_payload_existing_log_path(launch_payload)
    if current_log is None:
        # A known session without a readable transcript log has no neighbors;
        # that is a boundary, not an unknown session.
        deps.json_response(handler, 200, {"neighbor": None, "same_log": False})
        return
    log_paths = _session_log_paths_for_search(current_log, agent_backend=agent_backend, session_id=scan_session.thread_id)
    try:
        anchor_path, anchor_position = _decode_cursor_target(
            deps,
            cursor_values[0],
            kind="history",
            session=scan_session,
        )
    except MessageCursorError as exc:
        deps.json_response(handler, 409, {"error": str(exc)})
        return
    if anchor_path is None:
        deps.json_response(handler, 409, {"error": "cursor_invalid"})
        return
    anchor_index = next((index for index, path in enumerate(log_paths) if _same_log_path(path, anchor_path)), None)
    if anchor_index is None:
        deps.json_response(handler, 409, {"error": "cursor_invalid"})
        return
    if direction == "previous":
        _count, matches, _truncated = _search_chat_logs_bounded(
            log_paths[: anchor_index + 1], "*", limit=1, before_byte=anchor_position,
            order="latest", role=role, match_all=True,
        )
    else:
        next_position = _next_jsonl_record_byte(anchor_path, anchor_position)
        _count, matches, _truncated = _search_chat_logs_bounded(
            [anchor_path], "*", limit=1, after_byte=next_position,
            order="first", role=role, match_all=True,
        )
        if not matches:
            _count, matches, _truncated = _search_chat_logs_bounded(
                log_paths[anchor_index + 1 :], "*", limit=1,
                order="first", role=role, match_all=True,
            )
    if not matches:
        deps.json_response(handler, 200, {"neighbor": None, "same_log": False})
        return
    target = _attach_search_load_cursors(matches, session=scan_session, encode_cursor=deps.encode_message_cursor, query="")[0]
    target["same_log"] = _same_log_path(Path(matches[0].get("_log_path", "")), current_log)
    deps.json_response(handler, 200, {"neighbor": target, "same_log": bool(target["same_log"])})


def _last_user_request_matches(event: dict[str, Any], skip_prefix: str) -> bool:
    """Whether one projected event is a human request worth restating.

    A restate is a request to re-answer, so the candidates are the rows a
    person typed *as a question*. Harness-delivered user rows
    (``agent_internal_delivery``) are not the user's words, a restate block is
    the client's own composition (quoting it again would nest one quote inside
    another), and a slash command is an instruction to the harness whose text
    has no question in it.
    """
    if event.get("role") != "user":
        return False
    if event.get("agent_internal_delivery"):
        return False
    text = event.get("text")
    if not isinstance(text, str) or not text.strip():
        return False
    body = text.lstrip()
    if skip_prefix and body.startswith(skip_prefix):
        return False
    if body.startswith("/"):
        return False
    return True


def _line_may_hold_user_row(line: bytes) -> bool:
    """Raw-bytes prefilter for the reverse scan.

    Deliberately loose: the backends spell the same row differently
    (``"role": "user"``, ``"type": "user"``, ``"type": "user_message"``,
    OAR ``"kind": "turn_started"``), so the bare substring is the only
    spelling-independent test. A false positive costs one JSON parse; tool
    output — the bulk of a long log — almost never mentions users at all,
    which is what makes a full-file scan cheap.
    """
    return b"user" in line or b"turn_started" in line


def _read_last_user_request(
    log_paths: list[Path], *, skip_prefix: str
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    """Scan backwards for the newest human request.

    The unit is a *record*, never a projected page: the request the reader wants
    quoted is the one that opened the current turn, and a long turn writes
    thousands of tool rows after it. Rotation and resume leave earlier files in
    the backend's tree; they are searched newest-first when the bound one holds
    no request, still under a total byte cap.
    """
    stats = {"candidates": 0, "scanned_bytes": 0, "files": 0}
    for path in reversed(log_paths):
        try:
            size = int(path.stat().st_size)
        except OSError:
            continue
        if size <= 0:
            continue
        stats["files"] += 1
        try:
            records = _rollout_log._iter_jsonl_records_reverse(
                path, prefilter=_line_may_hold_user_row
            )
            for record in records:
                stats["candidates"] += 1
                stats["scanned_bytes"] = max(stats["scanned_bytes"], size - record.start)
                try:
                    event = _rollout_log._single_chat_event(record.obj)
                except (ValueError, KeyError, TypeError):
                    # A malformed record is not a request; one bad line deep in
                    # a long log must not fail the whole lookup.
                    continue
                if event is not None and _last_user_request_matches(event, skip_prefix):
                    return event, stats
                if stats["scanned_bytes"] >= LAST_USER_MAX_SCAN_BYTES:
                    break
        except OSError:
            continue
        if stats["scanned_bytes"] >= LAST_USER_MAX_SCAN_BYTES:
            break
    return None, stats


def handle_messages_last_user(handler: Any, *, session_id: str, query: str, manager: Any, deps: MessageRouteDeps) -> None:
    """The newest human request in a session, for the restate action.

    The answer is the log's, not whatever a browser happens to have rendered:
    a detached history window, a fresh page load, or a pruned row must not
    change what gets quoted. ``skip_prefix`` is supplied by the client so a
    second restate quotes the original request instead of its own block.
    """
    if not deps.require_auth(handler):
        handler._unauthorized()
        return
    manager.refresh_session_meta(session_id)
    session = manager.get_session(session_id)
    if session is None:
        deps.json_response(handler, 404, {"error": "unknown session"})
        return
    qs = urllib.parse.parse_qs(query)
    skip_prefix = (qs.get("skip_prefix") or [""])[0] or ""
    # The answer changes with every turn and becomes outgoing message content,
    # so no cache (browser, worker, or intermediary) may keep a copy: a stale
    # one quotes a request that is no longer the last.
    handler._codoxear_response_no_store = True
    identity = _message_transcript_identity(session)
    log_path = session.log_path
    if log_path is None or not log_path.exists():
        deps.json_response(handler, 200, {**identity, "message": None, "scanned_records": 0, "scanned_bytes": 0, "files": 0})
        return
    log_paths = _session_log_paths_for_search(log_path, agent_backend=session.agent_backend, session_id=session.thread_id)
    event, stats = _read_last_user_request(log_paths, skip_prefix=skip_prefix)
    message = None
    if event is not None:
        message = {
            "text": event.get("text"),
            "message_id": event.get("message_id"),
            "ts": event.get("ts"),
            "message_class": event.get("message_class"),
        }
    deps.json_response(handler, 200, {**identity, "message": message, **stats})


def handle_messages_window(handler: Any, *, session_id: str, query: str, manager: Any, deps: MessageRouteDeps) -> None:
    if not deps.require_auth(handler):
        handler._unauthorized()
        return
    manager.refresh_session_meta(session_id)
    session = manager.get_session(session_id)
    launch_payload = None if session is not None else _launch_payload_for_missing_session(deps, session_id)
    cursor_session = session if session is not None else (_launch_payload_cursor_session(launch_payload) if launch_payload else None)
    if cursor_session is None:
        deps.json_response(handler, 404, {"error": "unknown session"})
        return
    qs = urllib.parse.parse_qs(query)
    cursor_q = qs.get("cursor")
    if cursor_q is None or not cursor_q or not cursor_q[0].strip():
        deps.json_response(handler, 400, {"error": "cursor required"})
        return
    before_limit, before_error = _parse_bounded_query_int(qs, "before", default=30, min_value=0, max_value=100)
    after_limit, after_error = _parse_bounded_query_int(qs, "after", default=30, min_value=0, max_value=100)
    if before_error is not None or after_error is not None:
        deps.json_response(handler, 400, {"error": before_error or after_error})
        return
    try:
        log_path, position = _decode_cursor_target(deps, cursor_q[0], kind="history", session=cursor_session)
    except MessageCursorError as exc:
        deps.json_response(handler, 400, {"error": str(exc)})
        return
    if log_path is None or not log_path.exists():
        deps.json_response(handler, 409, {"error": "transcript_pending"})
        return
    cursor_session = SimpleNamespace(thread_id=cursor_session.thread_id, log_path=log_path)
    events, next_before, has_older, has_newer = _read_chat_window_around(
        log_path,
        position_byte=position,
        before_limit=before_limit,
        after_limit=after_limit,
        max_line_bytes=deps.transcript_search_max_line_bytes,
    )
    events = manager._attach_notification_texts(events)
    events = _attach_history_cursors_impl(events, session=cursor_session, encode_cursor=deps.encode_message_cursor)
    history_cursor = deps.encode_message_cursor(kind="history", session=cursor_session, pos=next_before) if has_older and next_before > 0 else None
    live_cursor = None
    if not has_newer:
        live_cursor = deps.encode_message_cursor(kind="live", session=cursor_session, pos=int(log_path.stat().st_size))
    identity = _message_transcript_identity(session) if session is not None else _launch_payload_response_base(launch_payload, encode_cursor=deps.encode_message_cursor)
    deps.json_response(
        handler,
        200,
        {
            **identity,
            "events": events,
            "history_cursor": history_cursor,
            "has_older": bool(has_older),
            "has_newer": bool(has_newer),
            "jumped_window": True,
            "live_cursor": live_cursor,
        },
    )


def handle_messages_tail(handler: Any, *, session_id: str, query: str, manager: Any, deps: MessageRouteDeps) -> None:
    if not deps.require_auth(handler):
        handler._unauthorized()
        return
    t0_total = time.perf_counter()
    manager.refresh_session_meta(session_id)
    s = manager.get_session(session_id)
    if not s:
        launch_payload = _launch_payload_for_missing_session(deps, session_id)
        if launch_payload is not None:
            events = _launch_payload_events_with_cursors(launch_payload, encode_cursor=deps.encode_message_cursor)
            deps.json_response(handler, 200, {**_launch_payload_response_base(launch_payload, encode_cursor=deps.encode_message_cursor), "events": events, "activity": None})
            deps.record_metric("api_messages_init_ms", (time.perf_counter() - t0_total) * 1000.0)
            return
        deps.json_response(handler, 404, {"error": "unknown session"})
        return
    qs = urllib.parse.parse_qs(query)
    limit, limit_error = _parse_bounded_query_int(qs, "limit", default=80, min_value=20, max_value=200)
    if limit_error is not None:
        deps.json_response(handler, 400, {"error": limit_error})
        return
    if s.log_path is None or (not s.log_path.exists()):
        _state, busy_val, queue_val, token_val = deps.message_runtime_snapshot(session_id, s)
        transcript = _message_transcript_identity(s)
        deps.json_response(
            handler,
            200,
            {
                **transcript,
                "live_cursor": None,
                "history_cursor": None,
                "events": [],
                "activity": None,
                "has_older": False,
                "busy": bool(busy_val),
                "queue_len": int(queue_val),
                "token": token_val,
            },
        )
        deps.record_metric("api_messages_init_ms", (time.perf_counter() - t0_total) * 1000.0)
        return
    events, before_byte, after_byte, has_older, activity = _rollout_log._read_chat_tail_page_with_activity(s.log_path, limit=limit)
    events = manager._attach_notification_texts(events)
    events = _attach_history_cursors_impl(events, session=s, encode_cursor=deps.encode_message_cursor)
    live_cursor = deps.encode_message_cursor(kind="live", session=s, pos=after_byte)
    history_cursor = deps.encode_message_cursor(kind="history", session=s, pos=before_byte) if has_older and before_byte > 0 else None
    _state, busy_val, queue_val, token_val = deps.message_runtime_snapshot(session_id, s)
    transcript = _message_transcript_identity(s)
    deps.json_response(
        handler,
        200,
        {
            **transcript,
            "live_cursor": live_cursor,
            "history_cursor": history_cursor,
            "events": events,
            "has_older": bool(has_older),
            "activity": activity,
            "busy": bool(busy_val),
            "queue_len": int(queue_val),
            "token": token_val,
        },
    )
    deps.record_metric("api_messages_init_ms", (time.perf_counter() - t0_total) * 1000.0)


def handle_messages_history(handler: Any, *, session_id: str, query: str, manager: Any, deps: MessageRouteDeps) -> None:
    if not deps.require_auth(handler):
        handler._unauthorized()
        return
    manager.refresh_session_meta(session_id)
    s = manager.get_session(session_id)
    if not s:
        launch_payload = _launch_payload_for_missing_session(deps, session_id)
        if launch_payload is not None:
            qs = urllib.parse.parse_qs(query)
            cursor_q = qs.get("cursor")
            if launch_payload.get("has_older") and launch_payload.get("_history_before_byte"):
                if cursor_q is None or not cursor_q or not cursor_q[0].strip():
                    deps.json_response(handler, 400, {"error": "cursor required"})
                    return
                cursor_session = _launch_payload_cursor_session(launch_payload)
                try:
                    before_byte = deps.decode_message_cursor(cursor_q[0], kind="history", session=cursor_session)
                except MessageCursorError as e:
                    deps.json_response(handler, 409, {"error": str(e)})
                    return
                log_path = cursor_session.log_path
                if log_path is None or not log_path.exists():
                    deps.json_response(handler, 404, {"error": "unknown session"})
                    return
                limit, limit_error = _parse_bounded_query_int(qs, "limit", default=60, min_value=20, max_value=200)
                if limit_error is not None:
                    deps.json_response(handler, 400, {"error": limit_error})
                    return
                events, next_before, has_older = _rollout_log._read_chat_history_page(log_path, before_byte=before_byte, limit=limit)
                events = _launch_payload_events_with_cursors({**launch_payload, "events": events}, encode_cursor=deps.encode_message_cursor)
                history_cursor = deps.encode_message_cursor(kind="history", session=cursor_session, pos=next_before) if has_older and next_before > 0 else None
                deps.json_response(
                    handler,
                    200,
                    {
                        **_public_launch_payload(launch_payload),
                        "history_cursor": history_cursor,
                        "events": events,
                        "has_older": bool(has_older),
                        "busy": False,
                        "queue_len": 0,
                        "token": None,
                    },
                )
                return
            events = _launch_payload_events_with_cursors(launch_payload, encode_cursor=deps.encode_message_cursor)
            deps.json_response(
                handler,
                200,
                {
                    **_public_launch_payload(launch_payload),
                    "history_cursor": None,
                    "events": events,
                    "has_older": False,
                    "busy": False,
                    "queue_len": 0,
                    "token": None,
                },
            )
            return
        deps.json_response(handler, 404, {"error": "unknown session"})
        return
    qs = urllib.parse.parse_qs(query)
    cursor_q = qs.get("cursor")
    if cursor_q is None or not cursor_q or not cursor_q[0].strip():
        deps.json_response(handler, 400, {"error": "cursor required"})
        return
    limit, limit_error = _parse_bounded_query_int(qs, "limit", default=60, min_value=20, max_value=200)
    if limit_error is not None:
        deps.json_response(handler, 400, {"error": limit_error})
        return
    if s.log_path is None or (not s.log_path.exists()):
        _state, busy_val, queue_val, token_val = deps.message_runtime_snapshot(session_id, s)
        transcript = _message_transcript_identity(s)
        deps.json_response(
            handler,
            200,
            {
                **transcript,
                "history_cursor": None,
                "events": [],
                "has_older": False,
                "busy": bool(busy_val),
                "queue_len": int(queue_val),
                "token": token_val,
            },
        )
        return
    # Use the lenient cursor decoder: the cursor is a signed token that
    # embeds its own log_path. After a broker re-bind (pending_bind → bound),
    # the session's log_path changes but old cursors still point to valid
    # log files. decode_message_cursor_target accepts the cursor's own
    # log_path if the file still exists.
    try:
        history_log_path, before_byte = _decode_cursor_target(deps, cursor_q[0], kind="history", session=s)
    except MessageCursorError as e:
        deps.json_response(handler, 409, {"error": str(e)})
        return
    events, next_before, has_older = _rollout_log._read_chat_history_page(history_log_path, before_byte=before_byte, limit=limit)
    events = manager._attach_notification_texts(events)
    cursor_session_for_encode = _cursor_session_from_path(s, history_log_path)
    events = _attach_history_cursors_impl(events, session=cursor_session_for_encode, encode_cursor=deps.encode_message_cursor)
    history_cursor = deps.encode_message_cursor(kind="history", session=cursor_session_for_encode, pos=next_before) if has_older and next_before > 0 else None
    _state, busy_val, queue_val, token_val = deps.message_runtime_snapshot(session_id, s)
    transcript = _message_transcript_identity(s)
    deps.json_response(
        handler,
        200,
        {
            **transcript,
            "history_cursor": history_cursor,
            "events": events,
            "has_older": bool(has_older),
            "busy": bool(busy_val),
            "queue_len": int(queue_val),
            "token": token_val,
        },
    )


def handle_messages_newer(handler: Any, *, session_id: str, query: str, manager: Any, deps: MessageRouteDeps) -> None:
    """The transcript events after a cursor, in log order.

    The forward-page mirror of ``handle_messages_history``: a reader scrolling
    down through restored history must reach the live tail without dead-ending
    mid-log. The cursor names an already rendered row, so the first event at
    exactly that byte position is the anchor and is skipped (at most one).
    When the chunk reaches EOF, ``live_cursor`` re-bases the live stream on the
    tail without a second request.
    """
    if not deps.require_auth(handler):
        handler._unauthorized()
        return
    manager.refresh_session_meta(session_id)
    s = manager.get_session(session_id)
    if not s:
        deps.json_response(handler, 404, {"error": "unknown session"})
        return
    qs = urllib.parse.parse_qs(query)
    cursor_q = qs.get("cursor")
    if cursor_q is None or not cursor_q or not cursor_q[0].strip():
        deps.json_response(handler, 400, {"error": "cursor required"})
        return
    try:
        # Lenient like history/window: a cursor may name a file the broker no
        # longer has bound (resume/rotation), and that file's rows are still the
        # rows the client is reading.
        log_path, position = _decode_cursor_target(deps, cursor_q[0], kind="history", session=s)
    except MessageCursorError as e:
        deps.json_response(handler, 409, {"error": str(e)})
        return
    limit, limit_error = _parse_bounded_query_int(qs, "limit", default=100, min_value=20, max_value=200)
    if limit_error is not None:
        deps.json_response(handler, 400, {"error": limit_error})
        return
    if log_path is None or (not log_path.exists()):
        deps.json_response(handler, 409, {"error": "transcript_pending"})
        return
    cursor_session = _cursor_session_from_path(s, log_path)
    events: list[dict[str, Any]] = []
    has_newer = False
    skipped_anchor = False
    for event in _iter_positioned_chat_events_forward(log_path, start_byte=position):
        if not skipped_anchor and event.get("_before_byte") == position:
            skipped_anchor = True
            continue
        if len(events) >= limit:
            has_newer = True
            break
        events.append(event)
    events = manager._attach_notification_texts(events)
    events = _attach_history_cursors_impl(events, session=cursor_session, encode_cursor=deps.encode_message_cursor)
    live_cursor = None
    # End of *a* file is not necessarily the end of the conversation: a rotated
    # or resumed transcript continues in the session's bound file. Only EOF of
    # that file may claim the tail, and only then is a live cursor minted.
    at_current_eof = False
    if not has_newer:
        try:
            size = int(log_path.stat().st_size)
        except OSError:
            size = 0
        at_current_eof = _same_log_file(log_path, s.log_path)
        if at_current_eof:
            live_cursor = deps.encode_message_cursor(kind="live", session=cursor_session, pos=size)
    has_newer = bool(has_newer or not at_current_eof)
    transcript = _message_transcript_identity(s)
    deps.json_response(
        handler,
        200,
        {
            **transcript,
            "events": events,
            "has_newer": bool(has_newer),
            "live_cursor": live_cursor,
        },
    )


def handle_messages_live(handler: Any, *, session_id: str, query: str, manager: Any, deps: MessageRouteDeps) -> None:
    if not deps.require_auth(handler):
        handler._unauthorized()
        return
    t0_total = time.perf_counter()
    manager.refresh_session_meta(session_id)
    s = manager.get_session(session_id)
    if not s:
        launch_payload = _launch_payload_for_missing_session(deps, session_id)
        if launch_payload is not None:
            events = _launch_payload_events_with_cursors(launch_payload, encode_cursor=deps.encode_message_cursor)
            deps.json_response(
                handler,
                200,
                {
                    **_launch_payload_response_base(launch_payload, encode_cursor=deps.encode_message_cursor),
                    "live_cursor": None,
                    "events": events,
                    "meta_delta": {"thinking": 0, "thinking_tokens": 0, "tool": 0, "system": 0},
                    "turn_start": False,
                    "turn_end": True,
                    "turn_aborted": False,
                    "busy": False,
                    "queue_len": 0,
                    "token": None,
                },
            )
            deps.record_metric("api_messages_poll_ms", (time.perf_counter() - t0_total) * 1000.0)
            return
        deps.json_response(handler, 404, {"error": "unknown session"})
        return
    qs = urllib.parse.parse_qs(query)
    cursor_q = qs.get("cursor")
    if cursor_q is None or not cursor_q or not cursor_q[0].strip():
        deps.json_response(handler, 400, {"error": "cursor required"})
        return
    if s.log_path is None or (not s.log_path.exists()):
        _state, busy_val, queue_val, token_val = deps.message_runtime_snapshot(session_id, s)
        transcript = _message_transcript_identity(s)
        deps.json_response(
            handler,
            200,
            {
                **transcript,
                "live_cursor": None,
                "events": [],
                "meta_delta": {"thinking": 0, "thinking_tokens": 0, "tool": 0, "system": 0},
                "turn_start": False,
                "turn_end": False,
                "turn_aborted": False,
                "busy": bool(busy_val),
                "queue_len": int(queue_val),
                "token": token_val,
            },
        )
        deps.record_metric("api_messages_poll_ms", (time.perf_counter() - t0_total) * 1000.0)
        return
    try:
        after_byte = deps.decode_message_cursor(cursor_q[0], kind="live", session=s)
    except MessageCursorError as e:
        deps.json_response(handler, 409, {"error": str(e)})
        return
    try:
        size = int(s.log_path.stat().st_size)
    except OSError:
        size = 0
    if size > after_byte:
        source_revision = log_revision(s.log_path)
        records, next_after = _rollout_log._read_jsonl_records_from_offset(
            s.log_path,
            after_byte,
            max_bytes=LIVE_POLL_READ_MAX_BYTES,
        )
    else:
        source_revision = None
        # A cursor at EOF is the steady state. Avoid opening/parsing the log
        # again; a later append makes ``size > after_byte`` and consumes only
        # those new bytes. Truncation retains the existing cursor-clamp
        # behavior of ``_read_jsonl_records_from_offset``.
        records, next_after = [], min(after_byte, size)
    payload = _project_live_record_window(
        records=records,
        next_after=next_after,
        log_path=s.log_path,
        after_byte=after_byte,
        source_revision=source_revision,
        session=s,
        session_id=session_id,
        manager=manager,
        deps=deps,
    )
    deps.json_response(handler, 200, payload)
    deps.record_metric("api_messages_poll_ms", (time.perf_counter() - t0_total) * 1000.0)


MESSAGE_GET_ROUTES = (
    ("export", handle_messages_export),
    ("search", handle_messages_search),
    ("neighbor", handle_messages_neighbor),
    ("last-user", handle_messages_last_user),
    ("window", handle_messages_window),
    ("tail", handle_messages_tail),
    ("history", handle_messages_history),
    ("newer", handle_messages_newer),
    ("live", handle_messages_live),
)
