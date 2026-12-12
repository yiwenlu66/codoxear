from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
import urllib.parse

from .cwd_suggest import cwd_suggestions
from .oar_models import list_oar_models as _list_oar_models


def _cursor_unavailable(_token: str, _session: Any) -> int:
    raise ValueError("cursor_unavailable")


JsonResponse = Callable[[Any, int, dict[str, Any]], None]
JsonResponseWithEtag = Callable[[Any, dict[str, Any]], None]
ReadJsonBody = Callable[..., dict[str, Any]]
RouteMatcher = Callable[..., str | None]


@dataclass(frozen=True)
class SessionRouteDeps:
    require_auth: Callable[[Any], bool]
    json_response: JsonResponse
    json_response_with_etag: JsonResponseWithEtag
    read_json_body: ReadJsonBody
    read_body: Callable[..., bytes]
    read_new_session_defaults: Callable[[], dict[str, Any]]
    tmux_available: Callable[[], bool]
    tmux_session_name: str
    # Sidebar order is mirrored into tmux window order from the exact array a
    # client renders. `None` means the host runs no mirror (route tests).
    note_listing_generation: Callable[[list[dict[str, Any]]], None] | None
    metrics_snapshot: Callable[[], dict[str, Any]]
    record_metric: Callable[[str, float], None]
    perf_counter: Callable[[], float]
    normalize_agent_backend: Callable[..., str]
    default_agent_backend: str
    resolve_dir_target: Callable[..., Path]
    describe_session_cwd: Callable[[Path], dict[str, Any]]
    list_resume_candidates_for_cwd: Callable[..., list[dict[str, Any]]]
    first_user_message_preview_from_log: Callable[[Path], str]
    parse_new_session_launch_request: Callable[[dict[str, Any]], Any]
    launch_request_validation_error: type[BaseException]
    session_launch_error: type[BaseException]
    # Decodes a signed live cursor for the named thread and log path.
    # Read acknowledgement requires it.
    decode_live_cursor: Callable[[str, Any], int] = _cursor_unavailable
    list_oar_models: Callable[..., dict[str, Any]] = _list_oar_models


def handle_session_get_route(
    handler: Any,
    *,
    path: str,
    query: str,
    manager: Any,
    deps: SessionRouteDeps,
    match_session_route: RouteMatcher,
) -> bool:
    if path == "/api/sessions":
        _handle_sessions_list(handler, manager=manager, deps=deps)
        return True
    if path == "/api/oar/models":
        _handle_oar_models(handler, query=query, deps=deps)
        return True
    if path == "/api/session_resume_candidates":
        _handle_session_resume_candidates(handler, query=query, manager=manager, deps=deps)
        return True
    if path == "/api/cwd-suggest":
        _handle_cwd_suggest(handler, query=query, deps=deps)
        return True
    if path == "/api/metrics":
        _handle_metrics(handler, deps=deps)
        return True

    session_id = match_session_route(path, "unread")
    if session_id is not None:
        _handle_unread_get(handler, session_id=session_id, manager=manager, deps=deps)
        return True

    session_id = match_session_route(path, "tail")
    if session_id is not None:
        _handle_tail(handler, session_id=session_id, manager=manager, deps=deps)
        return True

    session_id = match_session_route(path, "unattended")
    if session_id is not None:
        _handle_unattended_get(handler, session_id=session_id, manager=manager, deps=deps)
        return True

    return False


def handle_session_post_route(
    handler: Any,
    *,
    path: str,
    manager: Any,
    deps: SessionRouteDeps,
    match_session_route: RouteMatcher | None = None,
) -> bool:
    if path != "/api/sessions":
        if path == "/api/quick-sessions":
            _handle_quick_session_allocate(handler, manager=manager, deps=deps)
            return True
        session_id = match_session_route(path, "read") if match_session_route is not None else None
        if session_id is not None:
            _handle_read_post(handler, session_id=session_id, manager=manager, deps=deps)
            return True
        return False
    _handle_session_create(handler, manager=manager, deps=deps)
    return True


def _handle_unread_get(handler: Any, *, session_id: str, manager: Any, deps: SessionRouteDeps) -> None:
    """Completed-reply unread count for one session.

    The listing row is the primary surface; this route exists for a single
    session read and never scans a log (the count is published by the
    per-transcript index during the listing pass).
    """
    if not _authorized(handler, deps):
        return
    session = manager.get_session(session_id)
    if session is None:
        deps.json_response(handler, 404, {"error": "unknown session"})
        return
    deps.json_response(handler, 200, {"count": max(0, int(getattr(session, "unread_count", 0) or 0))})


def _handle_read_post(handler: Any, *, session_id: str, manager: Any, deps: SessionRouteDeps) -> None:
    """Acknowledge the rendered horizon named by the caller's live cursor.

    The cursor is the transcript's own signed ``live_cursor``: it names this
    transcript and a byte position, so an acknowledgement can never be applied
    to a replacement transcript (Pi ``/new``, resume of another file). The
    position is clamped to the last complete record at or before it, then folded
    into a monotone per-transcript horizon.
    """
    if not _authorized(handler, deps):
        return
    session = manager.get_session(session_id)
    if session is None:
        deps.json_response(handler, 404, {"error": "unknown session"})
        return
    obj = deps.read_json_body(handler)
    raw = obj.get("live_cursor")
    token = raw.strip() if isinstance(raw, str) else ""
    if not token:
        # A missing token must never mean "read the latest": the reader has to
        # name the horizon it actually rendered, or newer server-only output
        # would be marked read by a race.
        deps.json_response(handler, 400, {"error": "live_cursor required"})
        return
    # Both decode and apply must use the same binding even if the mutable
    # session is rebound by another request in the meantime.
    transcript = SimpleNamespace(thread_id=session.thread_id, log_path=session.log_path)
    try:
        pos = deps.decode_live_cursor(token, transcript)
    except (ValueError, FileNotFoundError):
        deps.json_response(handler, 409, {"error": "cursor_invalid"})
        return
    registry = getattr(manager, "_unread_index", None)
    applied = False
    if registry is not None:
        applied = registry.acknowledge(
            agent_backend=session.agent_backend,
            thread_id=transcript.thread_id,
            log_path=transcript.log_path,
            pos=pos,
            session_id=session_id,
        )
    deps.json_response(handler, 200, {"ok": True, "applied": bool(applied)})


def _authorized(handler: Any, deps: SessionRouteDeps) -> bool:
    if deps.require_auth(handler):
        return True
    handler._unauthorized()
    return False


def _handle_sessions_list(handler: Any, *, manager: Any, deps: SessionRouteDeps) -> None:
    if not _authorized(handler, deps):
        return
    t0 = deps.perf_counter()
    # The backend command inventory is only meaningful for the session whose
    # composer will use it; the caller names it so every other row stays small.
    query = urllib.parse.urlsplit(str(getattr(handler, "path", "") or "")).query
    qs = urllib.parse.parse_qs(query, keep_blank_values=True)
    # A request without the parameter is an older client, which reads the
    # inventory off every row; only a client that names the selection can be
    # given the trimmed payload.
    selected: str | None = str(qs["selected"][0] or "").strip() if "selected" in qs else None
    sessions = manager.list_sessions() if selected is None else manager.list_sessions(slash_commands_for=selected)
    if deps.note_listing_generation is not None:
        # Hand the rendered order to the tmux window mirror before the body is
        # written; the call only records a projection and never blocks.
        deps.note_listing_generation(sessions)
    recent_cwds = manager.recent_cwds()
    new_session_defaults = deps.read_new_session_defaults()
    external = manager.external_sessions().rows() if hasattr(manager, "external_sessions") else []
    dt_ms = (deps.perf_counter() - t0) * 1000.0
    deps.record_metric("api_sessions_ms", dt_ms)
    deps.json_response_with_etag(
        handler,
        {
            "sessions": sessions,
            "external": external,
            "recent_cwds": recent_cwds,
            "new_session_defaults": new_session_defaults,
            "tmux_available": deps.tmux_available(),
            "tmux_session_name": deps.tmux_session_name,
        },
    )


def _handle_session_resume_candidates(handler: Any, *, query: str, manager: Any, deps: SessionRouteDeps) -> None:
    if not _authorized(handler, deps):
        return
    qs = urllib.parse.parse_qs(query)
    cwd_raw = qs.get("cwd", [""])[0]
    try:
        agent_backend = deps.normalize_agent_backend(qs.get("agent_backend", [""])[0], default=deps.default_agent_backend)
    except ValueError as e:
        deps.json_response(handler, 400, {"error": str(e)})
        return
    try:
        cwd_path = deps.resolve_dir_target(str(cwd_raw), field_name="cwd")
    except ValueError as e:
        deps.json_response(handler, 400, {"error": str(e), "field": "cwd"})
        return
    info = deps.describe_session_cwd(cwd_path)
    rows = deps.list_resume_candidates_for_cwd(info["cwd"], agent_backend=agent_backend) if info["exists"] else []
    for row in rows:
        sid = row.get("session_id")
        log_path_raw = row.get("log_path")
        alias = manager.alias_get(sid) if isinstance(sid, str) and sid else ""
        preview = ""
        if isinstance(log_path_raw, str) and log_path_raw:
            preview = deps.first_user_message_preview_from_log(Path(log_path_raw))
        row["alias"] = alias
        row["first_user_message"] = preview
    deps.json_response(handler, 200, {"ok": True, **info, "sessions": rows})


def _handle_cwd_suggest(handler: Any, *, query: str, deps: SessionRouteDeps) -> None:
    if not _authorized(handler, deps):
        return
    qs = urllib.parse.parse_qs(query)
    path = qs.get("path", [""])[0]
    prefix = qs.get("prefix", [""])[0]
    result = cwd_suggestions(path, prefix=prefix)
    deps.json_response(
        handler,
        200,
        {"directories": result.directories, "truncated": result.truncated},
    )


def _handle_oar_models(handler: Any, *, query: str, deps: SessionRouteDeps) -> None:
    """Discover models only at the user's explicit New Session request."""
    if not _authorized(handler, deps):
        return
    qs = urllib.parse.parse_qs(query, keep_blank_values=True)
    runtime = qs.get("runtime", [""])[0].strip()
    if not runtime:
        deps.json_response(handler, 400, {"error": "runtime required"})
        return
    cwd = qs.get("cwd", [""])[0]
    try:
        result = deps.list_oar_models(
            runtime,
            cwd=cwd or None,
            refresh=qs.get("refresh", [""])[0] == "1",
        )
    except ValueError as exc:
        deps.json_response(handler, 400, {"error": str(exc)})
        return
    deps.json_response(handler, 200, result)


def _handle_metrics(handler: Any, *, deps: SessionRouteDeps) -> None:
    if not _authorized(handler, deps):
        return
    deps.json_response(handler, 200, {"metrics": deps.metrics_snapshot()})


def _handle_tail(handler: Any, *, session_id: str, manager: Any, deps: SessionRouteDeps) -> None:
    if not _authorized(handler, deps):
        return
    try:
        tail = manager.get_tail(session_id)
    except KeyError:
        deps.json_response(handler, 404, {"error": "unknown session"})
        return
    deps.json_response(handler, 200, {"tail": tail})


def _handle_unattended_get(handler: Any, *, session_id: str, manager: Any, deps: SessionRouteDeps) -> None:
    if not _authorized(handler, deps):
        return
    try:
        cfg = manager.unattended_get(session_id)
    except KeyError:
        deps.json_response(handler, 404, {"error": "unknown session"})
        return
    deps.json_response(handler, 200, {"ok": True, **cfg})


def _handle_quick_session_allocate(handler: Any, *, manager: Any, deps: SessionRouteDeps) -> None:
    """Reserve one quick-session slot. Creates no directory; spawns nothing."""
    if not _authorized(handler, deps):
        return
    # This endpoint takes no fields, but the request body must still be
    # consumed: the server keeps connections alive, and an unread body is
    # parsed as the next request line — the following request on that socket
    # then answers with an HTML error page instead of JSON.
    deps.read_body(handler)
    try:
        reserved = manager.allocate_quick_session()
    except OSError as e:
        detail = e.strerror or str(e)
        deps.json_response(handler, 500, {"error": f"quick workspace unavailable: {detail}"})
        return
    deps.json_response(handler, 200, {"ok": True, **reserved})


def _handle_session_create(handler: Any, *, manager: Any, deps: SessionRouteDeps) -> None:
    if not _authorized(handler, deps):
        return
    obj = deps.read_json_body(handler)
    try:
        launch_req = deps.parse_new_session_launch_request(obj)
    except deps.launch_request_validation_error as e:
        payload: dict[str, Any] = {"error": str(e)}
        field = getattr(e, "field", None)
        if field:
            payload["field"] = field
        deps.json_response(handler, 400, payload)
        return
    except ValueError as e:
        deps.json_response(handler, 400, {"error": str(e)})
        return
    try:
        res = manager.spawn_web_session(
            cwd=launch_req.cwd,
            args=launch_req.args,
            agent_backend=launch_req.agent_backend,
            resume_session_id=launch_req.resume_session_id,
            worktree_branch=launch_req.worktree_branch,
            model_provider=launch_req.model_provider,
            preferred_auth_method=launch_req.preferred_auth_method,
            model=launch_req.model,
            reasoning_effort=launch_req.reasoning_effort,
            service_tier=launch_req.service_tier,
            create_in_tmux=launch_req.create_in_tmux,
            **({"oar_runtime": launch_req.oar_runtime} if launch_req.agent_backend == "oar" else {}),
        )
    except ValueError as e:
        payload = {"error": str(e)}
        if str(e).startswith("cwd "):
            payload["field"] = "cwd"
        deps.json_response(handler, 400, payload)
        return
    except deps.session_launch_error as e:
        record = getattr(e, "record")
        deps.json_response(
            handler,
            500,
            {
                "error": str(e),
                "launch_attempt": record,
                "launch_id": record.get("launch_id"),
            },
        )
        return
    deps.json_response(handler, 200, {"ok": True, **res})
