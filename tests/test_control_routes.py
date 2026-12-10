import base64
import json
from pathlib import Path

import pytest

from codoxear.control_routes import ControlRouteDeps
from codoxear.control_routes import handle_control_get_route
from codoxear.control_routes import handle_control_post_route
from codoxear.server import _match_session_route
from codoxear.session_errors import SessionTextRequiredError


class NotReady(Exception):
    pass


class InjectionError(Exception):
    pass


class CommitUnknown(Exception):
    pass


class Handler:
    def __init__(self, body=None):
        self.body = body or {}
        self.unauthorized = False
        self.read_body_count = 0

    def _unauthorized(self):
        self.unauthorized = True


class Manager:
    def __init__(self):
        self.calls = []
        self.ready = True
        self.alias = ""

    def get_session(self, session_id):
        return None

    def delete_session(self, session_id):
        self.calls.append(("delete", session_id))
        return True

    def edit_session(self, session_id, **kwargs):
        self.calls.append(("edit", session_id, kwargs))
        self.alias = str(kwargs.get("name", "")).strip()
        return self.alias, {"priority_offset": 0.25, "snooze_until": None, "dependency_session_id": None}

    def alias_set(self, session_id, name):
        self.calls.append(("rename", session_id, name))
        self.alias = name.strip()
        return self.alias

    # The route re-reads the store after the projection, so the alias a response
    # reports is what the store holds then, not what the request asked for.
    def alias_get(self, session_id):
        return self.alias

    def reconcile_session_name(self, session_id):
        self.calls.append(("reconcile_name", session_id))
        return {"ok": True, "backend": "pi", "reason": "applied", "name": self.alias}

    def clear_pending_attachment(self, session_id):
        self.calls.append(("clear_pending", session_id))
        return {"ok": True, "pending_attachment": False}

    def clear_commit_unknown_send(self, session_id):
        self.calls.append(("clear_unknown", session_id))
        return {"ok": True, "commit_unknown_send": False}

    def send(self, session_id, text, *, allow_pending_attachment=False):
        self.calls.append(("send", session_id, text, allow_pending_attachment))
        return {"queued": False, "queue_len": 0}

    def update_live_settings(self, session_id, *, model=None, effort=None):
        self.calls.append(("settings", session_id, model, effort))
        return {"ok": True, "model": model, "effort": effort}

    def unattended_set(self, session_id, **kwargs):
        self.calls.append(("unattended", session_id, kwargs))
        return {"enabled": bool(kwargs.get("enabled")), "request": kwargs.get("request") or ""}

    def inject_keys(self, session_id, seq, *, interrupt=False):
        self.calls.append(("inject_keys", session_id, seq, interrupt))
        return {"ok": True}

    def attachment_staging_ready(self, session_id):
        self.calls.append(("ready", session_id))
        return self.ready

    def add_staged_attachment(self, session_id, **kwargs):
        self.calls.append(("stage_attachment", session_id, kwargs))
        entry = {
            "id": "att-1",
            "display_name": kwargs["display_name"],
            "filename": kwargs["filename"],
            "path": str(kwargs["path"]),
            "size": kwargs["size"],
            "created_ts": kwargs["created_ts"],
        }
        return {"ok": True, "attachment": entry, "attachments": [entry], "pending_attachment": True}

    def list_staged_attachments(self, session_id):
        self.calls.append(("list_attachments", session_id))
        return {"ok": True, "attachments": [], "pending_attachment": False}

    def remove_staged_attachment(self, session_id, attachment_id):
        self.calls.append(("remove_attachment", session_id, attachment_id))
        return {"ok": True, "removed": {"id": attachment_id}, "attachments": [], "pending_attachment": False}

    def clear_staged_attachments(self, session_id):
        self.calls.append(("clear_attachments", session_id))
        return {"ok": True, "removed_count": 1, "attachments": [], "pending_attachment": False}


def _deps(responses, *, staged=None, auth=True):
    staged_paths = staged if staged is not None else []

    def stage(session_id, filename, raw):
        path = Path("/tmp") / session_id / filename
        staged_paths.append((path, raw))
        return path

    return ControlRouteDeps(
        require_auth=lambda _handler: auth,
        json_response=lambda _handler, status, obj: responses.append((status, obj)),
        read_body=lambda handler: setattr(handler, "read_body_count", handler.read_body_count + 1) or b"",
        read_json_body=lambda handler, **_kwargs: handler.body,
        attach_upload_body_max_bytes=1024,
        attach_upload_max_bytes=512,
        stage_uploaded_file=stage,
        clean_unattended_cooldown_minutes=lambda value: int(value),
        clean_unattended_remaining_injections=lambda value, **_kwargs: int(value),
        session_not_ready_error=NotReady,
        session_injection_error=InjectionError,
        session_commit_unknown_error=CommitUnknown,
    )


def test_delete_route_reads_body_and_maps_unknown_to_404() -> None:
    class MissingManager(Manager):
        def delete_session(self, session_id):
            self.calls.append(("delete", session_id))
            return False

    responses = []
    handler = Handler()
    manager = MissingManager()
    assert handle_control_post_route(
        handler,
        path="/api/sessions/s1/delete",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert handler.read_body_count == 1
    assert manager.calls == [("delete", "s1")]
    assert responses == [(404, {"error": "unknown session"})]


def test_settings_route_sends_exactly_one_typed_codex_setting() -> None:
    responses = []
    manager = Manager()
    assert handle_control_post_route(
        Handler({"model": "gpt-5.4"}),
        path="/api/sessions/s1/settings",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert manager.calls == [("settings", "s1", "gpt-5.4", None)]
    assert responses == [(200, {"ok": True, "model": "gpt-5.4", "effort": None})]

    responses.clear()
    assert handle_control_post_route(
        Handler({"model": "gpt-5.4", "effort": "high"}),
        path="/api/sessions/s1/settings",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert responses == [(400, {"error": "exactly one of model or effort is required"})]


def test_send_route_preserves_allow_pending_and_commit_unknown_status() -> None:
    class UnknownManager(Manager):
        def send(self, session_id, text, *, allow_pending_attachment=False):
            self.calls.append(("send", session_id, text, allow_pending_attachment))
            raise CommitUnknown("maybe sent")

    responses = []
    manager = UnknownManager()
    assert handle_control_post_route(
        Handler({"text": "go", "allow_pending_attachment": True}),
        path="/api/sessions/s1/send",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert manager.calls == [("send", "s1", "go", True)]
    assert responses == [(504, {"error": "maybe sent", "commit_unknown": True})]


@pytest.mark.parametrize(("body", "staged", "status", "dispatched"), [
    ({"text": "", "allow_pending_attachment": True}, True, 200, True),
    ({"text": "", "allow_pending_attachment": True}, False, 400, True),
    ({"text": "", "allow_pending_attachment": True}, None, 400, True),
    ({"text": ""}, True, 400, False),
    ({"text": None, "allow_pending_attachment": True}, True, 400, False),
])
def test_send_route_requires_text_except_for_opted_in_staged_files(body, staged, status, dispatched) -> None:
    class AttachmentManager(Manager):
        def send(self, session_id, text, *, allow_pending_attachment=False):
            result = super().send(session_id, text, allow_pending_attachment=allow_pending_attachment)
            if staged is None:
                raise KeyError(session_id)
            if not staged:
                raise SessionTextRequiredError()
            return result

    manager = AttachmentManager()
    responses = []
    assert handle_control_post_route(
        Handler(body), path="/api/sessions/s1/send", manager=manager,
        deps=_deps(responses), match_session_route=_match_session_route,
    ) is True
    assert manager.calls == ([('send', 's1', '', True)] if dispatched else [])
    assert responses[0][0] == status
    if status == 400:
        assert responses[0][1] == {"error": "text required"}


def test_send_route_forwards_only_valid_optional_send_id() -> None:
    class CaptureManager:
        def __init__(self):
            self.calls = []

        def send(self, session_id, text, *, allow_pending_attachment=False, send_id=None):
            self.calls.append((session_id, text, allow_pending_attachment, send_id))
            return {"queued": False, "queue_len": 0}

    responses = []
    manager = CaptureManager()
    assert handle_control_post_route(
        Handler({"text": "go", "allow_pending_attachment": True, "send_id": " send-4 "}),
        path="/api/sessions/s1/send",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert manager.calls == [("s1", "go", True, "send-4")]
    assert responses == [(200, {"queued": False, "queue_len": 0})]

    responses.clear()
    assert handle_control_post_route(
        Handler({"text": "go", "send_id": "invalid id"}),
        path="/api/sessions/s1/send",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert manager.calls[-1] == ("s1", "go", False, None)
    assert responses == [(200, {"queued": False, "queue_len": 0})]


def test_send_route_returns_200_when_confirmed_send_reports_attachment_cleanup_error() -> None:
    class CleanupWarningManager(Manager):
        def send(self, session_id, text, *, allow_pending_attachment=False):
            self.calls.append(("send", session_id, text, allow_pending_attachment))
            return {"queued": False, "queue_len": 0, "attachment_cleanup_error": "staged_path outside session uploads"}

    responses = []
    manager = CleanupWarningManager()
    assert handle_control_post_route(
        Handler({"text": "go", "allow_pending_attachment": True}),
        path="/api/sessions/s1/send",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert manager.calls == [("send", "s1", "go", True)]
    assert responses == [(200, {"queued": False, "queue_len": 0, "attachment_cleanup_error": "staged_path outside session uploads"})]


def test_send_route_returns_200_when_confirmed_send_reports_state_cleanup_error() -> None:
    class CleanupWarningManager(Manager):
        def send(self, session_id, text, *, allow_pending_attachment=False):
            self.calls.append(("send", session_id, text, allow_pending_attachment))
            return {"queued": False, "queue_len": 0, "send_state_cleanup_error": "commit_unknown_send: commit_unknown.json write failed"}

    responses = []
    manager = CleanupWarningManager()
    assert handle_control_post_route(
        Handler({"text": "go"}),
        path="/api/sessions/s1/send",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert manager.calls == [("send", "s1", "go", False)]
    assert responses == [(200, {"queued": False, "queue_len": 0, "send_state_cleanup_error": "commit_unknown_send: commit_unknown.json write failed"})]


def test_attachment_list_remove_clear_routes() -> None:
    responses = []
    manager = Manager()
    assert handle_control_get_route(
        Handler(),
        path="/api/sessions/s1/attachments",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert manager.calls[-1] == ("list_attachments", "s1")
    assert responses[-1] == (200, {"ok": True, "attachments": [], "pending_attachment": False})
    assert handle_control_post_route(
        Handler({"id": "att-1"}),
        path="/api/sessions/s1/attachments/delete",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert manager.calls[-1] == ("remove_attachment", "s1", "att-1")
    assert responses[-1][0] == 200
    handler = Handler({})
    assert handle_control_post_route(
        handler,
        path="/api/sessions/s1/attachments/clear",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert handler.read_body_count == 1
    assert manager.calls[-1] == ("clear_attachments", "s1")
    assert responses[-1] == (200, {"ok": True, "removed_count": 1, "attachments": [], "pending_attachment": False})


def test_attachment_clear_maps_tamper_guard_failure_to_400() -> None:
    class TamperedManager(Manager):
        def clear_staged_attachments(self, session_id):
            self.calls.append(("clear_attachments", session_id))
            raise ValueError("session upload directory is a symlink")

    responses = []
    manager = TamperedManager()
    handler = Handler({})
    assert handle_control_post_route(
        handler,
        path="/api/sessions/s1/attachments/clear",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert handler.read_body_count == 1
    assert manager.calls == [("clear_attachments", "s1")]
    assert responses == [(400, {"error": "session upload directory is a symlink"})]


def test_pending_attachment_clear_maps_tamper_guard_failure_to_400() -> None:
    class TamperedManager(Manager):
        def clear_pending_attachment(self, session_id):
            self.calls.append(("clear_pending", session_id))
            raise ValueError("session upload directory is a symlink")

    responses = []
    manager = TamperedManager()
    handler = Handler({})
    assert handle_control_post_route(
        handler,
        path="/api/sessions/s1/pending_attachment/clear",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert handler.read_body_count == 0
    assert manager.calls == [("clear_pending", "s1")]
    assert responses == [(400, {"error": "session upload directory is a symlink"})]


def test_attachment_remove_requires_id_and_maps_unknown_attachment() -> None:
    responses = []
    assert handle_control_post_route(
        Handler({}),
        path="/api/sessions/s1/attachments/delete",
        manager=Manager(),
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert responses == [(400, {"error": "attachment id required"})]

    class MissingAttachment(Manager):
        def remove_staged_attachment(self, session_id, attachment_id):
            raise ValueError("unknown attachment")

    responses.clear()
    assert handle_control_post_route(
        Handler({"id": "missing"}),
        path="/api/sessions/s1/attachments/delete",
        manager=MissingAttachment(),
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert responses == [(404, {"error": "unknown attachment"})]


def test_unattended_route_rejects_legacy_text_field_and_validates_numbers() -> None:
    responses = []
    manager = Manager()
    assert handle_control_post_route(
        Handler({"text": "old"}),
        path="/api/sessions/s1/unattended",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert responses == [(400, {"error": "unknown field: text (use request)"})]
    responses.clear()
    assert handle_control_post_route(
        Handler({"enabled": True, "request": "continue", "cooldown_minutes": "3", "remaining_injections": "2"}),
        path="/api/sessions/s1/unattended",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert responses == [(200, {"ok": True, "enabled": True, "request": "continue"})]
    assert manager.calls == [("unattended", "s1", {"enabled": True, "request": "continue", "cooldown_minutes": 3, "remaining_injections": 2})]


def test_keys_route_is_not_exposed() -> None:
    responses = []
    manager = Manager()
    assert handle_control_post_route(
        Handler({"seq": "\\x1b[Z", "count": 3}),
        path="/api/sessions/s1/keys",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is False
    assert manager.calls == []
    assert responses == []


def test_interrupt_route_sends_escaped_esc_sequence() -> None:
    responses = []
    manager = Manager()
    handler = Handler()
    assert handle_control_post_route(
        handler,
        path="/api/sessions/s1/interrupt",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True
    assert handler.read_body_count == 1
    assert manager.calls == [("inject_keys", "s1", "\\x1b", True)]
    assert responses == [(200, {"ok": True, "broker": {"ok": True}})]


def test_attachment_list_projects_internal_paths_from_route_response() -> None:
    responses = []
    path = "/home/tester/.local/share/codoxear/uploads/s1/1000_doc.txt"

    class PathyManager(Manager):
        def list_staged_attachments(self, session_id):
            return {
                "ok": True,
                "attachments": [
                    {
                        "id": "att-1",
                        "display_name": "doc.txt",
                        "filename": "1000_doc.txt",
                        "path": path,
                        "size": 3,
                        "created_ts": 10.0,
                    }
                ],
                "pending_attachment": True,
            }

    assert handle_control_get_route(
        Handler(),
        path="/api/sessions/s1/attachments",
        manager=PathyManager(),
        deps=_deps(responses),
        match_session_route=_match_session_route,
    ) is True

    status, obj = responses[-1]
    assert status == 200
    assert obj["attachments"] == [{"id": "att-1", "display_name": "doc.txt", "filename": "1000_doc.txt", "size": 3, "created_ts": 10.0}]
    assert "path" not in obj["attachments"][0]
    assert path not in json.dumps(obj)


def test_inject_attachment_checks_readiness_before_decoding_or_staging() -> None:
    responses = []
    staged = []
    manager = Manager()
    manager.ready = False
    assert handle_control_post_route(
        Handler({"filename": "note.txt", "data_b64": base64.b64encode(b"hello").decode("ascii")}),
        path="/api/sessions/s1/inject_file",
        manager=manager,
        deps=_deps(responses, staged=staged),
        match_session_route=_match_session_route,
    ) is True
    assert manager.calls == [("ready", "s1")]
    assert staged == []
    assert responses == [(409, {"error": "wait for the current queue drain before attaching a file"})]


def test_inject_attachment_stages_without_backend_paste() -> None:
    responses = []
    staged = []
    manager = Manager()
    assert handle_control_post_route(
        Handler({"filename": "note.txt", "data_b64": base64.b64encode(b"hello").decode("ascii")}),
        path="/api/sessions/s1/inject_image",
        manager=manager,
        deps=_deps(responses, staged=staged),
        match_session_route=_match_session_route,
    ) is True
    path = Path("/tmp") / "s1" / "note.txt"
    assert staged == [(path, b"hello")]
    assert manager.calls[0] == ("ready", "s1")
    assert manager.calls[1][0:2] == ("stage_attachment", "s1")
    assert not any(call[0] == "inject_attachment" for call in manager.calls)
    status, obj = responses[-1]
    assert status == 200
    assert obj["ok"] is True
    assert "path" not in obj
    assert "path" not in obj["attachment"]
    assert "path" not in obj["attachments"][0]
    assert obj["attachment"]["id"] == "att-1"
    assert obj["attachments"][0]["id"] == "att-1"
    assert str(path) not in str(obj)
    assert obj["pending_attachment"] is True


# ---------------------------------------------------------------------------
# Full status matrix for the inject-attachment route (`_handle_inject_attachment`),
# driven entirely through the injected-deps seam (`handle_control_post_route` +
# `ControlRouteDeps`). This replaces the former `do_POST`/server-global
# monkeypatch coverage in `tests/test_file_upload.py`.
# ---------------------------------------------------------------------------

def _default_stage(session_id, filename, raw):
    return Path("/tmp") / session_id / filename


def _inject_deps(
    responses,
    *,
    auth=True,
    stage=_default_stage,
    body_max=1024,
    upload_max=512,
):
    """Build ControlRouteDeps for inject-attachment matrix tests.

    `stage` is overridable so each matrix case can force the exact failure
    mode without touching server globals."""
    return ControlRouteDeps(
        require_auth=lambda _handler: auth,
        json_response=lambda _handler, status, obj: responses.append((status, obj)),
        read_body=lambda handler: setattr(handler, "read_body_count", handler.read_body_count + 1) or b"",
        read_json_body=lambda handler, **_kwargs: handler.body,
        attach_upload_body_max_bytes=body_max,
        attach_upload_max_bytes=upload_max,
        stage_uploaded_file=stage,
        clean_unattended_cooldown_minutes=lambda value: int(value),
        clean_unattended_remaining_injections=lambda value, **_kwargs: int(value),
        session_not_ready_error=NotReady,
        session_injection_error=InjectionError,
        session_commit_unknown_error=CommitUnknown,
    )


def _good_body(**overrides):
    body = {"filename": "note.txt", "data_b64": base64.b64encode(b"hello").decode("ascii")}
    body.update(overrides)
    return body


def _post(handler_body, responses, *, manager=None, auth=True, stage=_default_stage):
    return handle_control_post_route(
        Handler(handler_body),
        path="/api/sessions/s1/inject_file",
        manager=manager or Manager(),
        deps=_inject_deps(responses, auth=auth, stage=stage),
        match_session_route=_match_session_route,
    )


def test_inject_attachment_happy_path_body_is_json_serializable_and_stage_only() -> None:
    responses = []
    manager = Manager()
    assert _post(_good_body(), responses, manager=manager) is True
    status, obj = responses[-1]
    assert status == 200
    # The whole 200 body must survive real json serialization (this recovers
    # the coverage the former _json_response-patching test blinded).
    json.dumps(obj)
    assert obj["ok"] is True
    assert "path" not in obj
    assert "path" not in obj["attachment"]
    assert "path" not in obj["attachments"][0]
    assert str(Path("/tmp") / "s1" / "note.txt") not in json.dumps(obj)
    assert obj["attachment"]["display_name"] == "note.txt"
    assert obj["attachment"]["size"] == 5
    assert manager.calls[1][0] == "stage_attachment"
    assert not any(call[0] == "inject_attachment" for call in manager.calls)


def test_inject_attachment_rejects_unauthorized_handler() -> None:
    responses = []
    handler = Handler(_good_body())
    # require_auth returns False -> handler._unauthorized() invoked, no response emitted.
    assert handle_control_post_route(
        handler,
        path="/api/sessions/s1/inject_file",
        manager=Manager(),
        deps=_inject_deps(responses, auth=False),
        match_session_route=_match_session_route,
    ) is True
    assert handler.unauthorized is True
    assert responses == []


def test_inject_attachment_missing_filename_is_400() -> None:
    responses = []
    assert _post(_good_body(filename="   "), responses) is True
    assert responses == [(400, {"error": "filename required"})]
    responses.clear()
    assert _post({"data_b64": "AAA"}, responses) is True
    assert responses == [(400, {"error": "filename required"})]


def test_inject_attachment_ignores_legacy_attachment_index() -> None:
    responses = []
    manager = Manager()
    for legacy_value in (0, 1, True, "1"):
        responses.clear()
        manager.calls.clear()
        assert _post(_good_body(attachment_index=legacy_value), responses, manager=manager) is True
        assert responses[-1][0] == 200
        assert not any(call[0] == "inject_attachment" for call in manager.calls)


def test_inject_attachment_missing_data_b64_is_400() -> None:
    responses = []
    assert _post(_good_body(data_b64=""), responses) is True
    assert responses == [(400, {"error": "data_b64 required"})]
    responses.clear()
    assert _post({"filename": "note.txt"}, responses) is True
    assert responses == [(400, {"error": "data_b64 required"})]


def test_inject_attachment_invalid_base64_is_400() -> None:
    responses = []
    assert _post(_good_body(data_b64="!!!not-base64!!!"), responses) is True
    assert responses == [(400, {"error": "invalid base64"})]


def test_inject_attachment_stage_oversize_is_413() -> None:
    responses = []
    def _oversize(session_id, filename, raw):
        raise ValueError("file too large (max 512 bytes)")
    assert _post(_good_body(), responses, stage=_oversize) is True
    assert responses == [(413, {"error": "file too large (max 512 bytes)"})]


def test_inject_attachment_stage_generic_value_error_is_400() -> None:
    responses = []
    def _bad_path(session_id, filename, raw):
        raise ValueError("bad path")
    assert _post(_good_body(), responses, stage=_bad_path) is True
    assert responses == [(400, {"error": "bad path"})]


def test_inject_attachment_readiness_key_error_is_404() -> None:
    responses = []
    class UnknownSession(Manager):
        def attachment_staging_ready(self, session_id):
            raise KeyError(session_id)
    assert _post(_good_body(), responses, manager=UnknownSession()) is True
    assert responses == [(404, {"error": "unknown session"})]


def test_inject_attachment_readiness_not_ready_is_409() -> None:
    responses = []
    class BusySession(Manager):
        def attachment_staging_ready(self, session_id):
            raise NotReady("session is busy")
    assert _post(_good_body(), responses, manager=BusySession()) is True
    assert responses == [(409, {"error": "session is busy"})]


def test_inject_attachment_readiness_generic_exception_is_409() -> None:
    responses = []
    class GlitchySession(Manager):
        def attachment_staging_ready(self, session_id):
            raise RuntimeError("state unavailable")
    assert _post(_good_body(), responses, manager=GlitchySession()) is True
    assert responses == [(409, {"error": "session state unavailable; wait before attaching a file"})]


def test_inject_attachment_readiness_false_is_409() -> None:
    responses = []
    manager = Manager()
    manager.ready = False
    assert _post(_good_body(), responses, manager=manager) is True
    assert responses == [(409, {"error": "wait for the current queue drain before attaching a file"})]


def test_inject_attachment_add_staged_key_error_is_404() -> None:
    responses = []
    class VanishedSession(Manager):
        def add_staged_attachment(self, session_id, **kwargs):
            raise KeyError(session_id)
    assert _post(_good_body(), responses, manager=VanishedSession()) is True
    assert responses == [(404, {"error": "unknown session"})]


def test_inject_attachment_add_staged_value_error_is_400() -> None:
    responses = []
    class BrokenStageRecord(Manager):
        def add_staged_attachment(self, session_id, **kwargs):
            raise ValueError("invalid staged attachment")
    assert _post(_good_body(), responses, manager=BrokenStageRecord()) is True
    assert responses == [(400, {"error": "invalid staged attachment"})]


def test_inject_attachment_ready_check_precedes_base64_decode() -> None:
    # A not-ready session must short-circuit before base64 decoding, so an
    # invalid payload never reaches the decoder when the session is busy.
    responses = []
    manager = Manager()
    manager.ready = False
    assert _post(_good_body(data_b64="!!!invalid!!!"), responses, manager=manager) is True
    assert responses == [(409, {"error": "wait for the current queue drain before attaching a file"})]


def test_rename_route_reports_the_backend_title_projection() -> None:
    responses = []
    manager = Manager()
    handled = handle_control_post_route(
        Handler({"name": "auth refactor"}),
        path="/api/sessions/s1/rename",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    )
    assert handled is True
    status, body = responses[-1]
    assert status == 200
    assert body["alias"] == "auth refactor"
    assert body["name_propagation"] == {
        "ok": True,
        "backend": "pi",
        "reason": "applied",
        "name": "auth refactor",
    }
    assert ("rename", "s1", "auth refactor") in manager.calls
    assert ("reconcile_name", "s1") in manager.calls


def test_rename_succeeds_even_when_the_title_projection_raises() -> None:
    class BrokenManager(Manager):
        def reconcile_session_name(self, session_id):
            raise RuntimeError("broker down")

    responses = []
    manager = BrokenManager()
    handle_control_post_route(
        Handler({"name": "still renamed"}),
        path="/api/sessions/s1/rename",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    )
    status, body = responses[-1]
    assert status == 200
    assert body["alias"] == "still renamed"
    assert body["name_propagation"]["ok"] is False
    assert body["name_propagation"]["reason"] == "error"
    assert "broker down" in body["name_propagation"]["detail"]


def test_rename_route_reports_the_alias_the_store_holds_after_adoption() -> None:
    """The projection can adopt a terminal title; the response must say so.

    The route used to echo the requested alias captured before the projection
    ran, so a rename that the projection then overturned reported the name the
    user asked for while the store held a different one.
    """

    class AdoptingManager(Manager):
        def reconcile_session_name(self, session_id):
            self.alias = "typed in the terminal"
            return {"ok": True, "backend": "pi", "reason": "adopted", "name": self.alias}

    responses = []
    manager = AdoptingManager()
    handle_control_post_route(
        Handler({"name": "mine"}),
        path="/api/sessions/s1/rename",
        manager=manager,
        deps=_deps(responses),
        match_session_route=_match_session_route,
    )
    status, body = responses[-1]
    assert status == 200
    assert body["alias"] == "typed in the terminal"
    assert body["name_propagation"]["reason"] == "adopted"
