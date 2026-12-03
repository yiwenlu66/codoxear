from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .review_comment_store import ReviewCommentStructureError


@dataclass(frozen=True)
class ReviewCommentRouteDeps:
    require_auth: Callable[[Any], bool]
    json_response: Callable[[Any, int, dict[str, Any]], None]
    read_json_body: Callable[[Any], dict[str, Any]]


def handle_review_comments_get_route(handler: Any, *, path: str, manager: Any, deps: ReviewCommentRouteDeps, match_session_route: Callable[..., Any]) -> bool:
    session_id = match_session_route(path, "review-comments")
    if session_id is None:
        return False
    if not deps.require_auth(handler):
        handler._unauthorized()
        return True
    try:
        result = manager.review_comments_get(session_id)
    except KeyError:
        deps.json_response(handler, 404, {"error": "unknown session"})
        return True
    deps.json_response(handler, 200, {"ok": True, **result})
    return True


def handle_review_comments_post_route(handler: Any, *, path: str, manager: Any, deps: ReviewCommentRouteDeps, match_session_route: Callable[..., Any]) -> bool:
    session_id = match_session_route(path, "review-comments")
    if session_id is None:
        return False
    if not deps.require_auth(handler):
        handler._unauthorized()
        return True
    obj = deps.read_json_body(handler)
    try:
        if not isinstance(obj, dict):
            raise ReviewCommentStructureError("body must be an object")
        result = manager.review_comments_apply(session_id, obj.get("ops"))
    except KeyError:
        deps.json_response(handler, 404, {"error": "unknown session"})
        return True
    except ReviewCommentStructureError as exc:
        deps.json_response(handler, 400, {"error": str(exc)})
        return True
    except ValueError as exc:
        deps.json_response(handler, 413, {"error": str(exc)})
        return True
    deps.json_response(handler, 200, {"ok": True, **result})
    return True
