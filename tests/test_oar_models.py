from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import threading
import urllib.parse

import pytest

from codoxear import oar_models
from codoxear.session_routes import SessionRouteDeps, handle_session_get_route


@pytest.fixture(autouse=True)
def clear_model_cache():
    oar_models._CACHE.clear()
    oar_models._INFLIGHT.clear()
    yield
    oar_models._CACHE.clear()
    oar_models._INFLIGHT.clear()


def ok_message(models=None):
    return {
        "runtime": "antigravity",
        "kind": "ok",
        "models": models if models is not None else [
            {"id": "gemini-default", "displayName": "Gemini Default", "default": True,
             "effortLevels": ["low", "high"], "defaultEffort": "high"},
        ],
    }


def test_bridge_subprocess_command_path_and_model_normalization(tmp_path, monkeypatch):
    bridge = tmp_path / "oar_bridge" / "oar-bridge.mjs"
    (bridge.parent / "node_modules" / "@botiverse" / "oar").mkdir(parents=True)
    bridge.write_text("// test bridge\n")
    monkeypatch.setattr(oar_models, "BRIDGE", bridge)
    monkeypatch.setenv("PATH", "/usr/bin")
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps({
            "t": "models", "runtime": "antigravity", "kind": "ok",
            "models": [
                {"id": "gemini-default", "displayName": "Gemini Default", "default": True,
                 "effortLevels": ["low", "medium", "high"], "defaultEffort": "medium",
                 "provider": {"id": "google", "displayName": "Google"}},
                {"id": "claude-opus", "effortLevels": ["high"], "disabledReason": "quota"},
                {"id": "", "displayName": "drop me"}, "not-an-object",
            ],
        }) + "\n")

    monkeypatch.setattr(oar_models.subprocess, "run", fake_run)
    result = oar_models.list_oar_models("antigravity", cwd=str(tmp_path), timeout_s=7)

    assert result == {
        "runtime": "antigravity", "kind": "ok",
        "models": [
            {"id": "gemini-default", "display_name": "Gemini Default", "default": True,
             "effort_levels": ["low", "medium", "high"], "default_effort": "medium",
             "disabled_reason": None, "provider": "Google"},
            {"id": "claude-opus", "display_name": "claude-opus", "default": False,
             "effort_levels": ["high"], "default_effort": None,
             "disabled_reason": "quota", "provider": None},
        ],
        "default_model": "gemini-default", "default_effort": "medium",
        "effort_levels": ["low", "medium", "high"],
    }
    argv, kwargs = calls[0]
    assert argv == ["node", str(bridge)]
    assert kwargs["cwd"] == str(bridge.parent)
    assert kwargs["timeout"] == 7
    assert kwargs["check"] is False
    assert kwargs["env"]["PATH"].startswith(str(Path.home() / ".local" / "bin") + ":")
    assert json.loads(kwargs["input"]) == {"t": "list_models", "runtime": "antigravity", "cwd": str(tmp_path)}


def test_missing_oar_dependencies_are_clean_and_uncached(tmp_path, monkeypatch):
    bridge = tmp_path / "missing" / "oar-bridge.mjs"
    monkeypatch.setattr(oar_models, "BRIDGE", bridge)
    expected = {"runtime": "codex", "kind": "unavailable", "detail": "OAR dependencies missing", "models": []}
    assert oar_models.list_oar_models("codex") == expected
    assert oar_models.list_oar_models("codex") == expected


def test_ok_cache_hit_refresh_bypass_and_ttl(monkeypatch):
    calls = []
    now = [100.0]
    monkeypatch.setattr(oar_models.time, "monotonic", lambda: now[0])

    def query(runtime, cwd, timeout_s):
        calls.append((runtime, cwd, timeout_s))
        return ok_message()

    monkeypatch.setattr(oar_models, "_query_bridge", query)
    first = oar_models.list_oar_models("antigravity")
    first["models"][0]["id"] = "caller-mutation"
    assert oar_models.list_oar_models("antigravity")["models"][0]["id"] == "gemini-default"
    assert len(calls) == 1

    assert oar_models.list_oar_models("antigravity", refresh=True)["kind"] == "ok"
    assert len(calls) == 2
    assert oar_models.list_oar_models("antigravity")["kind"] == "ok"
    assert len(calls) == 2

    now[0] += 61
    assert oar_models.list_oar_models("antigravity")["kind"] == "ok"
    assert len(calls) == 3


def test_cache_key_resolves_cwd_and_separates_runtimes(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(oar_models, "_query_bridge", lambda runtime, cwd, timeout: calls.append((runtime, cwd)) or ok_message())
    oar_models.list_oar_models("antigravity", cwd=str(tmp_path / "."))
    oar_models.list_oar_models("antigravity", cwd=str(tmp_path))
    assert calls == [("antigravity", str(tmp_path.resolve()))]
    oar_models.list_oar_models("codex", cwd=str(tmp_path))
    assert calls[-1] == ("codex", str(tmp_path.resolve()))


@pytest.mark.parametrize("kind", ["unauthenticated", "unavailable", "error"])
def test_error_states_are_never_cached(monkeypatch, kind):
    calls = []

    def query(runtime, cwd, timeout_s):
        calls.append(1)
        return {"runtime": runtime, "kind": kind, "detail": "try again", "models": []}

    monkeypatch.setattr(oar_models, "_query_bridge", query)
    for _ in range(2):
        assert oar_models.list_oar_models("antigravity") == {
            "runtime": "antigravity", "kind": kind, "detail": "try again", "models": [],
        }
    assert len(calls) == 2


def test_single_flight_dedupes_concurrent_callers(monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def query(runtime, cwd, timeout_s):
        calls.append(threading.get_ident())
        entered.set()
        assert release.wait(2)
        return ok_message()

    monkeypatch.setattr(oar_models, "_query_bridge", query)
    results = []
    first = threading.Thread(target=lambda: results.append(oar_models.list_oar_models("antigravity", cwd="/work")))
    second = threading.Thread(target=lambda: results.append(oar_models.list_oar_models("antigravity", cwd="/work", refresh=True)))
    first.start()
    assert entered.wait(1)
    second.start()
    release.set()
    first.join(2)
    second.join(2)
    assert not first.is_alive() and not second.is_alive()
    assert len(calls) == 1
    assert len(results) == 2 and results[0] == results[1]


def test_antigravity_nondefault_models_inherit_default_effort_levels(monkeypatch):
    monkeypatch.setattr(oar_models, "_query_bridge", lambda *_args: ok_message([
        {"id": "gemini-4-neon", "default": True, "effortLevels": ["low", "medium", "high", "xhigh"],
         "defaultEffort": "high"},
        {"id": "gemini-4-carbon", "displayName": "Gemini 4 Carbon"},
        {"id": "claude-opus-5-5", "effortLevels": ["low", "high"]},
    ]))
    result = oar_models.list_oar_models("antigravity")
    assert result["default_model"] == "gemini-4-neon"
    assert result["default_effort"] == "high"
    assert result["effort_levels"] == ["low", "medium", "high", "xhigh"]
    assert result["models"][1]["effort_levels"] == []


def test_effort_levels_fall_back_to_ordered_union_without_default_levels(monkeypatch):
    monkeypatch.setattr(oar_models, "_query_bridge", lambda *_args: ok_message([
        {"id": "a", "effortLevels": ["low", "high"]},
        {"id": "b", "effortLevels": ["medium", "low"]},
    ]))
    assert oar_models.list_oar_models("antigravity")["effort_levels"] == ["low", "high", "medium"]


def test_invalid_runtime_raises_value_error():
    with pytest.raises(ValueError, match="^unsupported OAR runtime: pi$"):
        oar_models.list_oar_models("pi")


class _Handler:
    def __init__(self):
        self.unauthorized = False

    def _unauthorized(self):
        self.unauthorized = True


class _Manager:
    def list_sessions(self):
        return []

    def recent_cwds(self):
        return []

    def external_sessions(self):
        return SimpleNamespace(rows=lambda: [])


def route_deps(lister, *, authenticated=True):
    responses = []

    def json_response(_handler, status, payload):
        responses.append((status, payload))

    deps = SessionRouteDeps(
        require_auth=lambda _handler: authenticated,
        json_response=json_response,
        json_response_with_etag=lambda _handler, payload: responses.append((200, payload)),
        read_json_body=lambda _handler: {},
        read_body=lambda _handler: b"",
        read_new_session_defaults=lambda: {},
        tmux_available=lambda: False,
        tmux_session_name="codoxear",
        note_listing_generation=None,
        metrics_snapshot=lambda: {},
        record_metric=lambda *_args: None,
        perf_counter=lambda: 1.0,
        normalize_agent_backend=lambda value, **_kwargs: value,
        default_agent_backend="pi",
        resolve_dir_target=lambda value, **_kwargs: Path(value),
        describe_session_cwd=lambda _path: {},
        list_resume_candidates_for_cwd=lambda *_args, **_kwargs: [],
        first_user_message_preview_from_log=lambda _path: "",
        parse_new_session_launch_request=lambda value: value,
        launch_request_validation_error=ValueError,
        session_launch_error=RuntimeError,
        list_oar_models=lister,
    )
    return deps, responses


def get_models(deps, query):
    handled = handle_session_get_route(
        _Handler(), path="/api/oar/models", query=query, manager=_Manager(), deps=deps,
        match_session_route=lambda *_args: None,
    )
    assert handled is True


def test_oar_models_route_requires_cookie_auth():
    calls = []
    deps, responses = route_deps(lambda *args, **kwargs: calls.append(1), authenticated=False)
    handler = _Handler()
    assert handle_session_get_route(
        handler, path="/api/oar/models", query="runtime=antigravity", manager=_Manager(), deps=deps,
        match_session_route=lambda *_args: None,
    )
    assert handler.unauthorized is True
    assert responses == [] and calls == []


@pytest.mark.parametrize("query", ["", "runtime=", "runtime=pi", "runtime=unknown"])
def test_oar_models_route_rejects_missing_or_invalid_runtime(query):
    deps, responses = route_deps(oar_models.list_oar_models)
    get_models(deps, query)
    assert responses[0][0] == 400
    assert "error" in responses[0][1]


def test_oar_models_route_forwards_cwd_and_refresh():
    calls = []

    def lister(runtime, *, cwd=None, refresh=False):
        calls.append((runtime, cwd, refresh))
        return {"runtime": runtime, "kind": "unavailable", "detail": "not installed", "models": []}

    deps, responses = route_deps(lister)
    query = urllib.parse.urlencode({"runtime": "codex", "cwd": "/tmp/project", "refresh": "1"})
    get_models(deps, query)
    assert calls == [("codex", "/tmp/project", True)]
    assert responses == [(200, {"runtime": "codex", "kind": "unavailable", "detail": "not installed", "models": []})]


def test_session_listing_never_calls_oar_model_discovery():
    def forbidden(*_args, **_kwargs):
        raise AssertionError("session listing spawned model discovery")

    deps, responses = route_deps(forbidden)
    handled = handle_session_get_route(
        _Handler(), path="/api/sessions", query="", manager=_Manager(), deps=deps,
        match_session_route=lambda *_args: None,
    )
    assert handled is True and responses[0][0] == 200
