"""Exercise the actual HTTP handler/parser, with a clock and broker-list seam."""
from datetime import datetime
import http.client
import http.server
import json
import socket
import threading
from types import SimpleNamespace

import pytest

from codoxear import server
from codoxear.auth import sign_cookie
from codoxear.rest_mode import RestConfig, RestMode
from codoxear.server_handler import make_server_handler


@pytest.fixture(params=["", "/companion"])
def api(tmp_path, monkeypatch, request):
    clock = [datetime(2026, 12, 10, 1).timestamp()]
    rest = RestMode(app_dir=tmp_path, config=RestConfig("00:00-07:00", 30, 2), clock=lambda: clock[0])
    list_calls = []
    def list_sessions(**kwargs):
        list_calls.append(kwargs)
        return []
    session = SimpleNamespace(log_path=None, thread_id="test", token=None, external=False)
    manager = SimpleNamespace(
        list_sessions=list_sessions, _voice_push=None,
        refresh_session_meta=lambda sid: None, get_session=lambda sid: session,
        get_state=lambda sid: {"busy": False},
        _runtime_status_from_state_and_log=lambda *args: SimpleNamespace(busy=False),
        _queue_len=lambda sid: 0,
    )
    monkeypatch.setattr(server, "MANAGER", manager)
    monkeypatch.setattr(server, "REST_MODE", rest)
    monkeypatch.setattr(server, "URL_PREFIX", request.param)
    monkeypatch.setattr(server, "HMAC_SECRET", b"rest-route-secret")
    monkeypatch.setattr(server, "_is_same_password", lambda pw: pw == "test")
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_server_handler(server))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(*httpd.server_address, timeout=3)
    cookie = f"{server.COOKIE_NAME}={sign_cookie({'v': 1}, secret=server.HMAC_SECRET)}"
    def call(method, path, body=None, auth=True):
        headers = {"Cookie": cookie} if auth else {}
        if isinstance(body, dict):
            body = json.dumps(body)
            headers["Content-Type"] = "application/json"
        connection.request(method, request.param + path, body=body, headers=headers)
        response = connection.getresponse()
        raw = response.read()
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = raw
        return response.status, payload
    yield SimpleNamespace(call=call, clock=clock, rest=rest, calls=list_calls, connection=connection,
                          address=httpd.server_address, prefix=request.param, cookie=cookie)
    connection.close()
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=3)


@pytest.mark.parametrize("method,path", [
    ("GET", "/api/sessions"), ("GET", "/api/sessions/test/messages"),
    ("GET", "/api/sessions/test/file/read?path=private.md"), ("GET", "/api/update/check"),
    ("GET", "/api/unknown"), ("GET", "/api/restless"),
    ("POST", "/api/sessions"), ("POST", "/api/sessions/test/send"),
    ("DELETE", "/api/sessions/snapshot/test"),
])
def test_gate_precedes_routing_and_drains_body(api, method, path):
    assert api.call("GET", "/api/me")[0] == 200
    original_socket = api.connection.sock
    status, payload = api.call(method, path, {"text": "must not send"})
    assert status == 423
    assert payload["error"] == "rest" and payload["rest"]["phase"] == "closed"
    assert api.calls == []
    assert api.call("GET", "/api/rest")[0] == 200
    assert api.connection.sock is original_socket, "consumed request must keep the same HTTP/1.1 socket usable"


@pytest.mark.parametrize("method,path", [
    ("GET", "/api/sessions"), ("POST", "/api/sessions/test/send"),
    ("DELETE", "/api/sessions/snapshot/test"), ("GET", "/api/rest"),
    ("GET", "/api/rest/digest"), ("POST", "/api/rest/unlock/request"),
    ("POST", "/api/rest/unlock"), ("POST", "/api/rest/rearm"),
    ("POST", "/api/rest/digest/dismiss"),
])
def test_unauthenticated_requests_get_401_not_rest(api, method, path):
    status, payload = api.call(method, path, auth=False)
    assert (status, payload) == (401, {"error": "unauthorized"})


def test_exempt_shell_auth_and_machine_hook(api):
    assert api.call("GET", "/")[0] == 200
    status, me = api.call("GET", "/api/me")
    assert status == 200 and me == {"ok": True, "rest": api.rest.state()}
    assert api.call("POST", "/api/login", {"password": "test"}, auth=False)[0] == 200
    assert api.call("POST", "/api/logout", {})[0] == 200
    assert api.call("POST", "/api/hooks/notify", {"agent": "still running"}) == (200, {"ignored": True})
    assert api.calls == []


def test_unlock_routes_and_rearm_restore_gate(api):
    assert api.call("POST", "/api/rest/unlock", {"reason": "incident"})[1]["error"] == "no_request"
    status, first = api.call("POST", "/api/rest/unlock/request", {})
    assert status == 200
    assert api.call("POST", "/api/rest/unlock/request", "")[1]["request"] == first["request"]
    assert api.call("POST", "/api/rest/unlock", {"reason": "incident"})[1]["error"] == "not_ready"
    api.clock[0] += 2
    assert api.call("POST", "/api/rest/unlock", {"reason": "x"})[1]["error"] == "reason_required"
    status, payload = api.call("POST", "/api/rest/unlock", {"reason": "urgent incident"})
    assert status == 200 and payload["phase"] == "unlocked"
    assert api.call("POST", "/api/hooks/notify", {})[0] == 200
    # Unknown paths prove routing is reached in unlocked instead of being gated.
    assert api.call("GET", "/api/unknown")[0] == 404
    assert api.call("POST", "/api/rest/rearm", {})[1]["phase"] == "closed"
    assert api.call("GET", "/api/sessions")[0] == 423
    assert api.call("POST", "/api/rest/rearm", "")[0] == 409


def test_expiry_digest_and_dismiss_routes(api):
    api.call("POST", "/api/rest/unlock/request", "")
    api.clock[0] += 602
    assert api.call("POST", "/api/rest/unlock", {"reason": "incident"})[1]["error"] == "expired"
    status, hidden = api.call("GET", "/api/rest/digest")
    assert status == 200 and hidden["sessions"] == [] and hidden["ledger"] == [] and not hidden["show"]
    assert api.calls == []
    api.clock[0] = datetime(2026, 12, 10, 7).timestamp()
    status, digest = api.call("GET", "/api/rest/digest")
    assert status == 200 and digest["show"] and len(api.calls) == 1
    assert api.call("POST", "/api/rest/digest/dismiss", {"window_start": digest["window"]["start_ts"]}) == (200, {"ok": True})
    assert api.call("GET", "/api/rest/digest")[1]["show"] is False
    assert api.call("POST", "/api/rest/digest/dismiss", {"window_start": "bad"})[0] == 400


def test_digest_route_suppressed_on_first_day_noon_and_shown_after_next_window(api, tmp_path, monkeypatch):
    clock = [datetime(2026, 12, 10, 12).timestamp()]
    noon_dir = tmp_path / "noon"
    noon_dir.mkdir()
    rest = RestMode(app_dir=noon_dir, config=RestConfig("00:00-07:00", 30, 2), clock=lambda: clock[0])
    monkeypatch.setattr(server, "REST_MODE", rest)
    status, hidden = api.call("GET", "/api/rest/digest")
    assert status == 200 and hidden["show"] is False and hidden["sessions"] == [] and hidden["ledger"] == []
    assert api.calls == []
    clock[0] = datetime(2026, 12, 11, 7).timestamp()
    status, digest = api.call("GET", "/api/rest/digest")
    assert status == 200 and digest["show"] is True and len(api.calls) == 1


def test_gate_rejects_large_upload_without_reading_body(api):
    with socket.create_connection(api.address, timeout=3) as connection:
        headers = (f"POST {api.prefix}/api/sessions/test/inject_file HTTP/1.1\r\nHost: test\r\n"
                   f"Cookie: {api.cookie}\r\nContent-Length: 100000000\r\n\r\n")
        connection.sendall(headers.encode())
        response = http.client.HTTPResponse(connection)
        response.begin()
        assert response.status == 423
        assert response.getheader("Connection") == "close"
        assert json.loads(response.read())["error"] == "rest"


def test_sse_open_before_rest_closes_at_boundary(api):
    api.clock[0] = datetime(2026, 12, 9, 23, 59, 59).timestamp()
    api.connection.request("GET", api.prefix + "/api/sessions/test/live", headers={"Cookie": api.cookie})
    response = api.connection.getresponse()
    assert response.status == 200
    assert response.readline() == b"event: message\n"
    assert response.readline().startswith(b"data: ")
    assert response.readline() == b"\n"
    api.clock[0] += 1
    assert response.read() == b"", "SSE must end rather than retaining a live activity channel during rest"
