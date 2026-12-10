from __future__ import annotations

from dataclasses import dataclass
import http.server
import json
from typing import Any, Callable
import urllib.parse

from .auth_routes import handle_auth_get_route
from .auth_routes import handle_auth_post_route
from .control_routes import handle_control_get_route
from .control_routes import handle_control_post_route
from .diagnostics_routes import handle_diagnostics_get_route
from .draft_routes import handle_draft_get_route
from .draft_routes import handle_draft_post_route
from .review_comment_routes import handle_review_comments_get_route, handle_review_comments_post_route
from .file_routes import handle_absolute_file_preview_route
from .file_routes import handle_file_get_route
from .file_routes import handle_file_write_post_route
from .file_routes import handle_global_file_post_route
from .git_routes import handle_git_get_route
from .hook_routes import handle_hook_post_route
from .message_routes import handle_messages_live_stream
from .message_routes import handle_messages_get_route
from .queue_routes import handle_queue_get_route
from .queue_routes import handle_queue_post_route
from .rest_routes import handle_rest_get_route, handle_rest_post_route
from .server_http import BadRequestError, request_body_size
from .session_routes import handle_session_get_route
from .session_routes import handle_session_post_route
from .session_snapshot_routes import handle_snapshot_delete_route
from .session_snapshot_routes import handle_snapshot_get_route
from .session_snapshot_routes import handle_snapshot_post_route
from .source_workspace_routes import handle_source_workspace_get_route
from .source_workspace_routes import handle_source_workspace_post_route
from .static_routes import handle_static_get_route
from .update_routes import handle_update_get_route
from .update_routes import handle_update_post_route
from .voice_routes import handle_voice_get_route
from .voice_routes import handle_voice_post_route


@dataclass(frozen=True)
class ServerHandlerDeps:
    url_prefix: str
    strip_url_prefix: Callable[[str, str], str | None]
    is_client_disconnect: Callable[[BaseException], bool]
    json_response: Callable[[http.server.BaseHTTPRequestHandler, int, dict[str, Any]], None]
    handle_route_exception: Callable[[http.server.BaseHTTPRequestHandler, Exception], None]
    read_body: Callable[..., bytes]
    bad_request_error: type[BaseException]
    request_payload_too_large_error: type[BaseException]
    manager: Callable[[], Any]
    match_session_route: Callable[..., Any]
    static_route_deps: Callable[[], Any]
    auth_route_deps: Callable[[], Any]
    voice_route_deps: Callable[[], Any]
    session_route_deps: Callable[[], Any]
    snapshot_route_deps: Callable[[], Any]
    diagnostics_route_deps: Callable[[], Any]
    queue_route_deps: Callable[[], Any]
    draft_route_deps: Callable[[], Any]
    review_comment_route_deps: Callable[[], Any]
    file_get_route_deps: Callable[[], Any]
    file_write_route_deps: Callable[[], Any]
    global_file_route_deps: Callable[[], Any]
    git_route_deps: Callable[[], Any]
    message_route_deps: Callable[[], Any]
    control_route_deps: Callable[[], Any]
    hook_route_deps: Callable[[], Any]
    update_route_deps: Callable[[], Any]
    source_workspace_route_deps: Callable[[], Any]
    rest_route_deps: Callable[[], Any] | None = None


class CodoxearHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "codoxear/0.1"
    deps: ServerHandlerDeps

    def parse_request(self) -> bool:
        # Reset per-request accounting before the stdlib parser can respond.
        self._codoxear_body_remaining = 0
        if not super().parse_request():
            return False
        try:
            self._codoxear_body_remaining = request_body_size(self)
        except BadRequestError as exc:
            self.close_connection = True
            self.deps.handle_route_exception(self, exc)
            return False
        return True

    def send_response(self, code: int, message: str | None = None) -> None:
        # An early route/auth/size response must never return unread bytes to
        # the HTTP/1 parser. Closing avoids blocking on a rejected upload.
        if code >= 200 and getattr(self, "_codoxear_body_remaining", 0):
            self.close_connection = True
        super().send_response(code, message)
        if code >= 200 and self.close_connection:
            self.send_header("Connection", "close")

    def handle_one_request(self) -> None:
        # A handler instance serves multiple requests on persistent HTTP/1.1.
        # Verification reads opt in per request, never per connection.
        self._codoxear_response_no_store = False
        try:
            super().handle_one_request()
        except Exception as exc:
            self.close_connection = True
            if self.deps.is_client_disconnect(exc):
                return
            raise
        finally:
            if getattr(self, "_codoxear_body_remaining", 0):
                self.close_connection = True

    def finish(self) -> None:
        try:
            super().finish()
        except Exception as exc:
            if self.deps.is_client_disconnect(exc):
                return
            raise

    def _unauthorized(self) -> None:
        self.deps.json_response(self, 401, {"error": "unauthorized"})

    def _parse_prefixed_request_path(self) -> tuple[urllib.parse.ParseResult, str] | None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if self.deps.url_prefix:
            if path == self.deps.url_prefix:
                location = self.deps.url_prefix + "/"
                if parsed.query:
                    location = location + "?" + parsed.query
                self.send_response(308)
                self.send_header("Location", location)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            stripped = self.deps.strip_url_prefix(self.deps.url_prefix, path)
            if stripped is None:
                self.send_error(404)
                return None
            path = stripped
        return parsed, path

    def _rest_gate(self, path: str) -> bool:
        if (not path.startswith("/api/") or path in {
            "/api/me", "/api/login", "/api/logout", "/api/rest", "/api/hooks/notify",
        } or path.startswith("/api/rest/") or self.deps.rest_route_deps is None):
            return False
        deps = self.deps.rest_route_deps()
        if not deps.require_auth(self):
            return False
        state = deps.rest.state()
        if state["phase"] != "closed":
            return False
        # Drain ordinary JSON requests so HTTP/1.1 can stay alive. A rejected
        # large upload closes instead of waiting for its body to finish.
        if getattr(self, "_codoxear_body_remaining", 0) > 64 * 1024:
            self.close_connection = True
        else:
            self.deps.read_body(self, limit=64 * 1024)
        self.deps.json_response(self, 423, {"error": "rest", "rest": state})
        return True

    def _handle_static_get(self, path: str, query: str) -> bool:
        return handle_static_get_route(
            self,
            path=path,
            query=query,
            deps=self.deps.static_route_deps(),
        )

    def _handle_voice_get(self, path: str, query: str) -> bool:
        manager = self.deps.manager()
        return handle_voice_get_route(
            self,
            path=path,
            query=query,
            voice_push=getattr(manager, "_voice_push", None),
            deps=self.deps.voice_route_deps(),
        )

    def _read_json_body(self, *, limit: int = 2 * 1024 * 1024, too_large_error: str | None = None) -> dict[str, Any]:
        try:
            body = self.deps.read_body(self, limit=limit)
        except self.deps.request_payload_too_large_error as exc:
            if too_large_error:
                raise self.deps.request_payload_too_large_error(too_large_error) from exc
            raise
        try:
            body_text = body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise self.deps.bad_request_error("request body must be utf-8") from exc
        if not body_text.strip():
            raise self.deps.bad_request_error("empty request body")
        try:
            obj = json.loads(body_text)
        except json.JSONDecodeError as exc:
            raise self.deps.bad_request_error("invalid json body") from exc
        if not isinstance(obj, dict):
            raise self.deps.bad_request_error("invalid json body (expected object)")
        return obj

    def _handle_voice_post(self, path: str) -> bool:
        manager = self.deps.manager()
        return handle_voice_post_route(
            self,
            path=path,
            voice_push=getattr(manager, "_voice_push", None),
            deps=self.deps.voice_route_deps(),
        )

    def do_GET(self) -> None:
        try:
            parsed = self._parse_prefixed_request_path()
            if parsed is None:
                return
            url, path = parsed
            if self._rest_gate(path):
                return
            manager = self.deps.manager()
            if self._handle_static_get(path, url.query):
                return
            if handle_auth_get_route(self, path=path, deps=self.deps.auth_route_deps()):
                return
            if self.deps.rest_route_deps is not None and handle_rest_get_route(
                self, path=path, manager=manager, deps=self.deps.rest_route_deps(),
            ):
                return
            if self._handle_voice_get(path, url.query):
                return
            if handle_snapshot_get_route(self, path=path, manager=manager, deps=self.deps.snapshot_route_deps()):
                return
            if handle_session_get_route(
                self,
                path=path,
                query=url.query,
                manager=manager,
                deps=self.deps.session_route_deps(),
                match_session_route=self.deps.match_session_route,
            ):
                return
            if handle_control_get_route(
                self,
                path=path,
                manager=manager,
                deps=self.deps.control_route_deps(),
                match_session_route=self.deps.match_session_route,
            ):
                return
            if handle_diagnostics_get_route(
                self,
                path=path,
                manager=manager,
                deps=self.deps.diagnostics_route_deps(),
                match_session_route=self.deps.match_session_route,
            ):
                return
            if handle_queue_get_route(
                self,
                path=path,
                manager=manager,
                deps=self.deps.queue_route_deps(),
                match_session_route=self.deps.match_session_route,
            ):
                return
            if handle_review_comments_get_route(self, path=path, manager=manager, deps=self.deps.review_comment_route_deps(), match_session_route=self.deps.match_session_route):
                return
            if handle_draft_get_route(
                self,
                path=path,
                manager=manager,
                deps=self.deps.draft_route_deps(),
                match_session_route=self.deps.match_session_route,
            ):
                return
            if handle_file_get_route(
                self,
                path=path,
                query=url.query,
                manager=manager,
                deps=self.deps.file_get_route_deps(),
                match_session_route=self.deps.match_session_route,
            ):
                return
            if handle_git_get_route(
                self,
                path=path,
                query=url.query,
                manager=manager,
                deps=self.deps.git_route_deps(),
                match_session_route=self.deps.match_session_route,
            ):
                return
            session_id = self.deps.match_session_route(path, "live")
            if session_id is not None:
                handle_messages_live_stream(
                    self,
                    session_id=session_id,
                    query=url.query,
                    manager=manager,
                    deps=self.deps.message_route_deps(),
                )
                return
            if handle_messages_get_route(
                self,
                path=path,
                query=url.query,
                manager=manager,
                deps=self.deps.message_route_deps(),
                match_session_route=self.deps.match_session_route,
            ):
                return
            if handle_update_get_route(self, path=path, deps=self.deps.update_route_deps()):
                return
            if handle_source_workspace_get_route(
                self,
                path=path,
                deps=self.deps.source_workspace_route_deps(),
            ):
                return
            self.send_error(404)
        except KeyError:
            self.deps.json_response(self, 404, {"error": "unknown session"})
        except Exception as exc:
            self.deps.handle_route_exception(self, exc)

    def do_POST(self) -> None:
        try:
            parsed = self._parse_prefixed_request_path()
            if parsed is None:
                return
            url, path = parsed
            if self._rest_gate(path):
                return
            manager = self.deps.manager()
            if handle_auth_post_route(self, path=path, deps=self.deps.auth_route_deps()):
                return
            if self.deps.rest_route_deps is not None and handle_rest_post_route(
                self, path=path, deps=self.deps.rest_route_deps(),
            ):
                return
            if self._handle_voice_post(path):
                return
            if handle_snapshot_post_route(self, path=path, manager=manager, deps=self.deps.snapshot_route_deps()):
                return
            if handle_session_post_route(
                self,
                path=path,
                manager=manager,
                deps=self.deps.session_route_deps(),
                match_session_route=self.deps.match_session_route,
            ):
                return
            if handle_global_file_post_route(
                self,
                path=path,
                manager=manager,
                deps=self.deps.global_file_route_deps(),
            ):
                return
            if handle_absolute_file_preview_route(
                self,
                path=path,
                query=url.query,
                deps=self.deps.file_get_route_deps(),
            ):
                return
            if handle_file_write_post_route(
                self,
                path=path,
                manager=manager,
                deps=self.deps.file_write_route_deps(),
                match_session_route=self.deps.match_session_route,
            ):
                return
            if handle_control_post_route(
                self,
                path=path,
                manager=manager,
                deps=self.deps.control_route_deps(),
                match_session_route=self.deps.match_session_route,
            ):
                return
            if handle_queue_post_route(
                self,
                path=path,
                manager=manager,
                deps=self.deps.queue_route_deps(),
                match_session_route=self.deps.match_session_route,
            ):
                return
            if handle_review_comments_post_route(self, path=path, manager=manager, deps=self.deps.review_comment_route_deps(), match_session_route=self.deps.match_session_route):
                return
            if handle_draft_post_route(
                self,
                path=path,
                manager=manager,
                deps=self.deps.draft_route_deps(),
                match_session_route=self.deps.match_session_route,
            ):
                return
            if handle_hook_post_route(self, path=path, deps=self.deps.hook_route_deps()):
                return
            if handle_update_post_route(self, path=path, deps=self.deps.update_route_deps()):
                return
            if handle_source_workspace_post_route(
                self,
                path=path,
                deps=self.deps.source_workspace_route_deps(),
            ):
                return
            self.send_error(404)
        except KeyError:
            self.deps.json_response(self, 404, {"error": "unknown session"})
        except Exception as exc:
            self.deps.handle_route_exception(self, exc)

    def do_DELETE(self) -> None:
        try:
            parsed = self._parse_prefixed_request_path()
            if parsed is None:
                return
            _url, path = parsed
            if self._rest_gate(path):
                return
            manager = self.deps.manager()
            if handle_snapshot_delete_route(self, path=path, manager=manager, deps=self.deps.snapshot_route_deps()):
                return
            self.send_error(404)
        except Exception as exc:
            self.deps.handle_route_exception(self, exc)

    def log_message(self, fmt: str, *args: Any) -> None:
        return


def make_handler_class(deps: ServerHandlerDeps) -> type[CodoxearHandler]:
    class Handler(CodoxearHandler):
        pass

    Handler.deps = deps
    Handler.__name__ = "Handler"
    Handler.__qualname__ = "Handler"
    return Handler


def make_server_handler(server: Any) -> type[CodoxearHandler]:
    return make_handler_class(
        ServerHandlerDeps(
            url_prefix=server.URL_PREFIX,
            strip_url_prefix=server._strip_url_prefix,
            is_client_disconnect=server._is_client_disconnect,
            json_response=lambda handler, status, obj: server._json_response(handler, status, obj),
            handle_route_exception=lambda handler, exc: server._handle_route_exception(handler, exc),
            read_body=server._read_body,
            bad_request_error=server.BadRequestError,
            request_payload_too_large_error=server.RequestPayloadTooLargeError,
            manager=lambda: server.MANAGER,
            match_session_route=server._match_session_route,
            static_route_deps=lambda: server._route_deps_factory().static_route_deps(),
            auth_route_deps=lambda: server._route_deps_factory().auth_route_deps(),
            voice_route_deps=lambda: server._route_deps_factory().voice_route_deps(),
            session_route_deps=lambda: server._route_deps_factory().session_route_deps(),
            snapshot_route_deps=lambda: server._route_deps_factory().snapshot_route_deps(),
            diagnostics_route_deps=lambda: server._route_deps_factory().diagnostics_route_deps(),
            queue_route_deps=lambda: server._route_deps_factory().queue_route_deps(),
            draft_route_deps=lambda: server._route_deps_factory().draft_route_deps(),
            review_comment_route_deps=lambda: server._route_deps_factory().review_comment_route_deps(),
            file_get_route_deps=lambda: server._route_deps_factory().file_get_route_deps(),
            file_write_route_deps=lambda: server._route_deps_factory().file_write_route_deps(),
            global_file_route_deps=lambda: server._route_deps_factory().global_file_route_deps(),
            git_route_deps=lambda: server._route_deps_factory().git_route_deps(),
            message_route_deps=lambda: server._route_deps_factory().message_route_deps(),
            control_route_deps=lambda: server._route_deps_factory().control_route_deps(),
            hook_route_deps=lambda: server._route_deps_factory().hook_route_deps(),
            update_route_deps=lambda: server._route_deps_factory().update_route_deps(),
            source_workspace_route_deps=lambda: server._route_deps_factory().source_workspace_route_deps(),
            rest_route_deps=lambda: server._route_deps_factory().rest_route_deps(),
        )
    )
