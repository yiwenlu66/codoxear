from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import urllib.parse

from codoxear.session_routes import SessionRouteDeps
from codoxear.session_routes import handle_session_get_route
from codoxear.session_routes import handle_session_post_route


class _FakeHandler:
    path = "/api/sessions"

    def __init__(self) -> None:
        self.unauthorized = False

    def _unauthorized(self) -> None:
        self.unauthorized = True


class _ValidationError(Exception):
    def __init__(self, message: str, *, field: str | None = None) -> None:
        super().__init__(message)
        self.field = field


class _LaunchError(RuntimeError):
    def __init__(self, message: str, record: dict[str, object]) -> None:
        super().__init__(message)
        self.record = record


class _FakeManager:
    def __init__(self) -> None:
        self.spawn_args: dict[str, object] | None = None
        self.quick_error: OSError | None = None
        self.listing_selection: list[object] = []

    def allocate_quick_session(self):
        if self.quick_error is not None:
            raise self.quick_error
        return {"slot": 3, "name": "Quick Session 03", "cwd": "/home/u/codoxear-quick/quick-03"}

    def list_sessions(self, *, slash_commands_for=None):
        self.listing_selection.append(slash_commands_for)
        return [{"id": "s1"}]

    def recent_cwds(self):
        return ["/repo"]

    def alias_get(self, sid: str) -> str:
        return f"alias-{sid}"

    def get_tail(self, sid: str) -> str:
        if sid == "missing":
            raise KeyError(sid)
        return "tail text"

    def unattended_get(self, sid: str):
        if sid == "missing":
            raise KeyError(sid)
        return {"enabled": True, "request": "continue"}

    def spawn_web_session(self, **kwargs):
        self.spawn_args = kwargs
        return {"id": "new-session"}


def _match_session_route(path: str, *parts: str) -> str | None:
    expected = "/api/sessions/s1/" + "/".join(parts)
    if path == expected:
        return "s1"
    missing = "/api/sessions/missing/" + "/".join(parts)
    if path == missing:
        return "missing"
    return None


def _deps(**overrides):
    responses: list[tuple[int, dict[str, object]]] = []
    etag_payloads: list[dict[str, object]] = []
    metrics: list[tuple[str, float]] = []
    counter = iter([10.0, 10.123])

    def json_response(_handler, status: int, payload: dict[str, object]) -> None:
        responses.append((status, payload))

    def json_response_with_etag(_handler, payload: dict[str, object]) -> None:
        etag_payloads.append(payload)

    deps = SessionRouteDeps(
        require_auth=lambda _handler: True,
        json_response=json_response,
        json_response_with_etag=json_response_with_etag,
        read_json_body=lambda _handler, **_kwargs: {},
        read_body=lambda _handler, **_kwargs: b"{}",
        read_new_session_defaults=lambda: {"backend": "codex"},
        tmux_available=lambda: True,
        tmux_session_name="codoxear",
        note_listing_generation=None,
        metrics_snapshot=lambda: {"api_sessions_ms": {"count": 1}},
        record_metric=lambda name, value: metrics.append((name, value)),
        perf_counter=lambda: next(counter),
        normalize_agent_backend=lambda raw, *, default="codex": raw or default,
        default_agent_backend="codex",
        resolve_dir_target=lambda raw, *, field_name: Path(raw),
        describe_session_cwd=lambda cwd: {"cwd": str(cwd), "exists": True},
        list_resume_candidates_for_cwd=lambda cwd, *, agent_backend: [{"session_id": "s1", "log_path": "/tmp/log.jsonl"}],
        first_user_message_preview_from_log=lambda path: f"first:{path.name}",
        parse_new_session_launch_request=lambda obj: SimpleNamespace(
            cwd="/repo",
            args=["--search"],
            agent_backend="codex",
            resume_session_id=None,
            worktree_branch=None,
            model_provider="openai",
            preferred_auth_method="api-key",
            model="gpt-5",
            reasoning_effort="medium",
            service_tier="default",
            create_in_tmux=False,
        ),
        launch_request_validation_error=_ValidationError,
        session_launch_error=_LaunchError,
    )
    for name, value in overrides.items():
        object.__setattr__(deps, name, value)
    return deps, responses, etag_payloads, metrics


def test_handle_session_get_route_lists_sessions_with_etag_and_metric() -> None:
    deps, responses, etag_payloads, metrics = _deps()
    handled = handle_session_get_route(
        _FakeHandler(),
        path="/api/sessions",
        query="",
        manager=_FakeManager(),
        deps=deps,
        match_session_route=_match_session_route,
    )
    assert handled is True
    assert responses == []
    assert etag_payloads == [
        {
            "sessions": [{"id": "s1"}],
            "external": [],
            "recent_cwds": ["/repo"],
            "new_session_defaults": {"backend": "codex"},
            "tmux_available": True,
            "tmux_session_name": "codoxear",
        }
    ]
    assert metrics[0][0] == "api_sessions_ms"
    assert abs(metrics[0][1] - 123.0) < 1e-9


def test_the_listing_only_trims_the_command_inventory_for_a_client_that_names_the_selection() -> None:
    # No parameter: an older client reads the inventory off every row.
    deps, _responses, _etags, _metrics = _deps()
    manager = _FakeManager()
    _FakeHandler.path = "/api/sessions"
    handle_session_get_route(
        _FakeHandler(), path="/api/sessions", query="", manager=manager, deps=deps,
        match_session_route=_match_session_route,
    )
    assert manager.listing_selection == [None]

    # The parameter's presence is the opt-in; empty means "nothing selected".
    deps, _responses, _etags, _metrics = _deps()
    handler = _FakeHandler()
    handler.path = "/api/sessions?selected="
    handle_session_get_route(
        handler, path="/api/sessions", query="selected=", manager=manager, deps=deps,
        match_session_route=_match_session_route,
    )
    deps, _responses, _etags, _metrics = _deps()
    handler = _FakeHandler()
    handler.path = "/api/sessions?selected=broker-9"
    handle_session_get_route(
        handler, path="/api/sessions", query="selected=broker-9", manager=manager, deps=deps,
        match_session_route=_match_session_route,
    )
    assert manager.listing_selection == [None, "", "broker-9"]


def test_oar_resume_candidates_use_the_servers_app_dir(tmp_path, monkeypatch) -> None:
    import json
    from codoxear import server

    app = tmp_path / "configured-app"
    cwd = tmp_path / "workspace"
    cwd.mkdir()
    root = app / "sessions/oar"
    root.mkdir(parents=True)
    log = root / "session.jsonl"
    log.write_text(json.dumps({"type": "oar_session_open", "sessionId": "native", "cwd": str(cwd)}) + "\n")
    monkeypatch.setattr(server, "APP_DIR", app)
    assert server._sessions_dir_for_backend("oar") == root
    assert server._read_session_meta(log)["id"] == "native"
    deps, responses, _, _ = _deps(list_resume_candidates_for_cwd=server._list_resume_candidates_for_cwd)
    assert handle_session_get_route(
        _FakeHandler(), path="/api/session_resume_candidates",
        query=urllib.parse.urlencode({"cwd": str(cwd), "agent_backend": "oar"}),
        manager=_FakeManager(), deps=deps, match_session_route=_match_session_route,
    )
    status, body = responses[0]
    assert status == 200
    assert [(r["session_id"], r["log_path"], r["agent_backend"]) for r in body["sessions"]] == [("native", str(log), "oar")]


def test_handle_session_get_route_resume_candidates_adds_alias_and_preview() -> None:
    deps, responses, _etag_payloads, _metrics = _deps()
    handled = handle_session_get_route(
        _FakeHandler(),
        path="/api/session_resume_candidates",
        query="cwd=/repo&agent_backend=pi",
        manager=_FakeManager(),
        deps=deps,
        match_session_route=_match_session_route,
    )
    assert handled is True
    assert responses == [
        (
            200,
            {
                "ok": True,
                "cwd": "/repo",
                "exists": True,
                "sessions": [
                    {
                        "session_id": "s1",
                        "log_path": "/tmp/log.jsonl",
                        "alias": "alias-s1",
                        "first_user_message": "first:log.jsonl",
                    }
                ],
            },
        )
    ]


def test_handle_session_get_route_cwd_suggest_lists_immediate_directories() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        (root / "project").mkdir()
        (root / ".hidden").mkdir()
        (root / "notes.txt").write_text("not a directory", encoding="utf-8")
        deps, responses, _etag_payloads, _metrics = _deps()
        query = urllib.parse.urlencode({"path": str(root)})
        assert handle_session_get_route(
            _FakeHandler(),
            path="/api/cwd-suggest",
            query=query,
            manager=_FakeManager(),
            deps=deps,
            match_session_route=_match_session_route,
        ) is True
        assert responses == [
            (
                200,
                {
                    "directories": [{"name": "project", "path": str(root / "project")}],
                    "truncated": False,
                },
            )
        ]

        responses.clear()
        assert handle_session_get_route(
            _FakeHandler(),
            path="/api/cwd-suggest",
            query=urllib.parse.urlencode({"path": str(root), "prefix": "."}),
            manager=_FakeManager(),
            deps=deps,
            match_session_route=_match_session_route,
        ) is True
        assert responses[0][0] == 200
        directories = responses[0][1]["directories"]
        assert isinstance(directories, list)
        # `prefix` is a real case-insensitive filter applied before the cap, so a
        # large directory cannot hide the fragment being completed; it therefore
        # also selects which names the hidden-dot rule can reveal.
        assert {(item["name"], item["path"]) for item in directories if isinstance(item, dict)} == {
            (".hidden", str(root / ".hidden")),
        }
        assert responses[0][1]["truncated"] is False

        responses.clear()
        assert handle_session_get_route(
            _FakeHandler(),
            path="/api/cwd-suggest",
            query=urllib.parse.urlencode({"path": str(root), "prefix": "PRO"}),
            manager=_FakeManager(),
            deps=deps,
            match_session_route=_match_session_route,
        ) is True
        assert [item["name"] for item in responses[0][1]["directories"]] == ["project"]


def test_cwd_suggest_reports_truncation_for_completion_callers() -> None:
    from codoxear.cwd_suggest import CWD_SUGGEST_LIMIT, cwd_suggestions

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        for index in range(CWD_SUGGEST_LIMIT + 3):
            (root / f"dir-{index:03d}").mkdir()
        (root / "file.txt").write_text("x", encoding="utf-8")

        everything = cwd_suggestions(root)
        assert len(everything.directories) == CWD_SUGGEST_LIMIT
        assert everything.truncated is True
        # Deterministic order, so the hidden tail is stable across requests.
        assert [item["name"] for item in everything.directories] == [
            f"dir-{index:03d}" for index in range(CWD_SUGGEST_LIMIT)
        ]

        wide = cwd_suggestions(root, prefix="dir-01")
        assert wide.truncated is False
        assert [item["name"] for item in wide.directories] == [
            f"dir-{index:03d}" for index in range(10, 20)
        ]

        narrow = cwd_suggestions(root, prefix="dir-02")
        assert narrow.truncated is False
        assert [item["name"] for item in narrow.directories] == [
            f"dir-{index:03d}" for index in range(20, 30)
        ]

        missing = cwd_suggestions(root / "absent")
        assert missing.directories == []
        assert missing.truncated is False


def test_handle_session_get_route_tail_and_unattended_map_unknown_session() -> None:
    deps, responses, _etag_payloads, _metrics = _deps()
    manager = _FakeManager()
    assert handle_session_get_route(
        _FakeHandler(),
        path="/api/sessions/s1/tail",
        query="",
        manager=manager,
        deps=deps,
        match_session_route=_match_session_route,
    ) is True
    assert handle_session_get_route(
        _FakeHandler(),
        path="/api/sessions/missing/unattended",
        query="",
        manager=manager,
        deps=deps,
        match_session_route=_match_session_route,
    ) is True
    assert responses == [(200, {"tail": "tail text"}), (404, {"error": "unknown session"})]


def test_handle_session_post_route_validation_error_preserves_field() -> None:
    deps, responses, _etag_payloads, _metrics = _deps(
        parse_new_session_launch_request=lambda _obj: (_ for _ in ()).throw(_ValidationError("bad cwd", field="cwd"))
    )
    handled = handle_session_post_route(
        _FakeHandler(),
        path="/api/sessions",
        manager=_FakeManager(),
        deps=deps,
    )
    assert handled is True
    assert responses == [(400, {"error": "bad cwd", "field": "cwd"})]


def test_handle_session_post_route_spawns_with_launch_request_fields() -> None:
    deps, responses, _etag_payloads, _metrics = _deps()
    manager = _FakeManager()
    handled = handle_session_post_route(
        _FakeHandler(),
        path="/api/sessions",
        manager=manager,
        deps=deps,
    )
    assert handled is True
    assert responses == [(200, {"ok": True, "id": "new-session"})]
    assert manager.spawn_args == {
        "cwd": "/repo",
        "args": ["--search"],
        "agent_backend": "codex",
        "resume_session_id": None,
        "worktree_branch": None,
        "model_provider": "openai",
        "preferred_auth_method": "api-key",
        "model": "gpt-5",
        "reasoning_effort": "medium",
        "service_tier": "default",
        "create_in_tmux": False,
    }


def test_handle_session_post_route_allocates_a_quick_slot() -> None:
    deps, responses, _etag_payloads, _metrics = _deps()
    handled = handle_session_post_route(
        _FakeHandler(),
        path="/api/quick-sessions",
        manager=_FakeManager(),
        deps=deps,
    )
    assert handled is True
    assert responses == [
        (200, {"ok": True, "slot": 3, "name": "Quick Session 03", "cwd": "/home/u/codoxear-quick/quick-03"})
    ]


def test_handle_session_post_route_reports_an_unusable_quick_root() -> None:
    deps, responses, _etag_payloads, _metrics = _deps()
    manager = _FakeManager()
    manager.quick_error = OSError(28, "No space left on device")
    handled = handle_session_post_route(
        _FakeHandler(),
        path="/api/quick-sessions",
        manager=manager,
        deps=deps,
    )
    assert handled is True
    assert responses == [(500, {"error": "quick workspace unavailable: No space left on device"})]


def test_cwd_suggest_never_offers_build_or_tooling_artifacts() -> None:
    from codoxear.cwd_suggest import cwd_suggestions

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        for name in ("src", "docs", "__pycache__", "node_modules", ".git", "venvs"):
            (root / name).mkdir()
        (root / "README.md").write_text("x", encoding="utf-8")

        suggested = [item["name"] for item in cwd_suggestions(root).directories]
        assert suggested == ["docs", "src", "venvs"]

        assert cwd_suggestions(root, prefix="__p").directories == []
        assert cwd_suggestions(root, prefix="node").directories == []
