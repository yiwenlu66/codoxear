from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .rest_mode import RestConflict, RestMode
from .server_http import BadRequestError


@dataclass(frozen=True)
class RestRouteDeps:
    require_auth: Callable[[Any], bool]
    json_response: Callable[[Any, int, dict[str, Any]], None]
    read_body: Callable[..., bytes]
    read_json_body: Callable[..., dict[str, Any]]
    rest: RestMode


def handle_rest_get_route(handler: Any, *, path: str, manager: Any, deps: RestRouteDeps) -> bool:
    if path not in {"/api/rest", "/api/rest/digest"}:
        return False
    if not deps.require_auth(handler):
        handler._unauthorized()
        return True
    payload = deps.rest.state() if path == "/api/rest" else deps.rest.digest(manager.list_sessions)
    deps.json_response(handler, 200, payload)
    return True


def handle_rest_post_route(handler: Any, *, path: str, deps: RestRouteDeps) -> bool:
    if path not in {"/api/rest/unlock/request", "/api/rest/unlock", "/api/rest/rearm", "/api/rest/digest/dismiss"}:
        return False
    if not deps.require_auth(handler):
        handler._unauthorized()
        return True
    try:
        if path == "/api/rest/unlock/request":
            deps.read_body(handler)
            payload = deps.rest.request_unlock()
        elif path == "/api/rest/unlock":
            obj = deps.read_json_body(handler)
            payload = deps.rest.unlock(obj.get("reason"))
        elif path == "/api/rest/rearm":
            deps.read_body(handler)
            payload = deps.rest.rearm()
        else:
            obj = deps.read_json_body(handler)
            window_start = obj.get("window_start")
            if isinstance(window_start, bool) or not isinstance(window_start, int):
                raise BadRequestError("window_start must be an integer")
            deps.rest.dismiss_digest(window_start)
            payload = {"ok": True}
    except RestConflict as exc:
        deps.json_response(handler, 409, {"error": str(exc), "rest": exc.rest})
        return True
    deps.json_response(handler, 200, payload)
    return True
