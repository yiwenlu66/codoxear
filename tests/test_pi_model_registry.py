"""Pi runtime model registry: probe parsing, caching, and its two consumers.

The subprocess seam ``codoxear.pi_registry._run_probe`` is replaced by a fake
in every test that needs registry rows, so no test starts a real ``pi``. The
one test that executes the real seam runs a harmless Python child instead.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

import pytest

from codoxear import pi_registry
from codoxear.launch_config import LaunchConfigPaths
from codoxear.launch_config import normalize_requested_pi_reasoning_effort
from codoxear.launch_config import read_new_session_defaults
from codoxear.launch_config import read_pi_launch_defaults
from codoxear.launch_defaults_runtime import launch_defaults_signature
from codoxear.launch_defaults_runtime import read_new_session_defaults_cached
from codoxear.pi_log import pi_model_context_window
from codoxear.pi_log import pi_token_update
from codoxear.pi_registry import PiRegistryModel
from codoxear.pi_registry import _run_probe as real_run_probe  # bound before conftest stubs the seam
from codoxear.pi_registry import pi_context_windows
from codoxear.pi_registry import pi_model_registry
from codoxear.pi_registry import pi_registry_fingerprint
from codoxear.pi_registry import pi_registry_signature

VIRTUAL_LEVEL_MAP = {
    "off": None,
    "minimal": "minimal",
    "low": None,
    "medium": None,
    "high": None,
    "xhigh": "xhigh",
    "max": "max",
}

REGISTRY_MODELS = [
    {
        "provider": "openai-codex",
        "id": "gpt-6-sol",
        "name": "GPT-6 Sol",
        "contextWindow": 272000,
        "maxTokens": 128000,
        "reasoning": True,
        "api": "openai-codex-responses",
        "input": ["text", "image"],
    },
    {
        "provider": "dexgem-autoswitch",
        "id": "gpt-6-sol",
        "name": "GPT-6 Sol (auto)",
        "contextWindow": 920000,
        "maxTokens": 128000,
        "reasoning": True,
        "api": "pi-virtual",
        "input": ["text"],
        "thinkingLevelMap": VIRTUAL_LEVEL_MAP,
    },
    {
        "provider": "dexgem-autoswitch",
        "id": "plain-flash",
        "name": "Plain Flash",
        "contextWindow": 131072,
        "maxTokens": 8192,
        "reasoning": False,
        "api": "pi-virtual",
        "input": ["text"],
    },
    {
        "provider": "openai-codex",
        "id": "gpt-6-luna",
        "contextWindow": 0,
        "reasoning": True,
        "thinkingLevelMap": {"xhigh": "xhigh", "minimal": None},
    },
]

MALFORMED_MODELS = [
    "not-a-row",
    {"provider": "", "id": "no-provider"},
    {"provider": "no-id"},
    {"provider": 7, "id": "numeric-provider"},
    {"provider": "openai-codex", "id": "   "},
    # A repeated (provider, id) keeps the first row.
    {"provider": "dexgem-autoswitch", "id": "gpt-6-sol", "name": "duplicate", "contextWindow": 1, "reasoning": False},
]

STORE_REFRESH_ROWS_A = [
    {
        "provider": "plugin-refresh",
        "id": "plugin-alpha",
        "name": "Plugin Alpha",
        "contextWindow": 640000,
        "reasoning": True,
        "thinkingLevelMap": {
            "off": None,
            "minimal": "minimal",
            "low": None,
            "medium": None,
            "high": None,
            "xhigh": "xhigh",
            "max": None,
        },
    },
    {
        "provider": "plugin-refresh",
        "id": "plugin-beta",
        "contextWindow": 131072,
        "reasoning": False,
    },
]

STORE_REFRESH_ROWS_B = [
    {
        "provider": "plugin-refresh",
        "id": "plugin-alpha",
        "contextWindow": 900000,
        "reasoning": True,
        "thinkingLevelMap": {
            "off": None,
            "minimal": None,
            "low": "low",
            "medium": None,
            "high": "high",
            "xhigh": None,
            "max": None,
        },
    },
]


def _response(models: object) -> str:
    return "\n".join(
        [
            "extension banner that is not json",
            json.dumps({"type": "extension_ui_request", "id": "other"}),
            json.dumps(
                {
                    "id": pi_registry.PI_REGISTRY_QUERY_ID,
                    "type": "response",
                    "command": "get_available_models",
                    "success": True,
                    "data": {"models": models},
                }
            ),
            "",
        ]
    )


class FakeProbe:
    """Stands in for the ``pi --mode rpc`` child; records what it was given."""

    def __init__(self, *outputs: object) -> None:
        self.outputs = list(outputs)
        self.calls: list[dict] = []

    def __call__(self, argv, *, env, cwd, timeout):
        self.calls.append(
            {
                "argv": list(argv),
                "env": dict(env),
                "cwd": cwd,
                "timeout": timeout,
                "external_dir_existed": os.path.isdir(env.get("CODOXEAR_EXTERNAL_DIR", "")),
            }
        )
        output = self.outputs[min(len(self.calls), len(self.outputs)) - 1]
        if isinstance(output, BaseException):
            raise output
        return output


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def agent_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temp Pi agent dir plus a resolvable fake ``pi`` executable."""
    root = tmp_path / "pi-home" / "agent"
    root.mkdir(parents=True)
    (root / "models.json").write_text('{"providers": {}}\n', encoding="utf-8")
    (root / "settings.json").write_text("{}\n", encoding="utf-8")
    fake_pi = tmp_path / "bin" / "pi"
    fake_pi.parent.mkdir()
    fake_pi.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_pi.chmod(0o755)
    monkeypatch.setenv("PI_BIN", str(fake_pi))
    return root


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(pi_registry, "_now", clock)
    return clock


def _install(monkeypatch: pytest.MonkeyPatch, *outputs: object) -> FakeProbe:
    probe = FakeProbe(*outputs)
    monkeypatch.setattr(pi_registry, "_run_probe", probe)
    return probe


def _registry(agent_dir: Path) -> tuple[PiRegistryModel, ...]:
    return pi_model_registry(models_path=agent_dir / "models.json", settings_path=agent_dir / "settings.json")


def _bump_mtime(path: Path) -> None:
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))


def _await_probe(timeout: float = 5.0) -> None:
    """Join the in-flight background probe so its publication is observable."""
    thread = pi_registry._PROBE_THREAD
    if thread is not None:
        thread.join(timeout)
        assert not thread.is_alive(), "probe thread did not finish"


def _launch_paths(agent_dir: Path) -> LaunchConfigPaths:
    return LaunchConfigPaths(
        pi_settings_path=agent_dir / "settings.json",
        pi_models_path=agent_dir / "models.json",
        pi_auth_path=agent_dir / "auth.json",
    )


# --- parsing ---------------------------------------------------------------


def test_registry_rows_are_parsed_ordered_and_follow_pi_thinking_rule(agent_dir, monkeypatch):
    _install(monkeypatch, _response([*REGISTRY_MODELS, *MALFORMED_MODELS]))

    rows = _registry(agent_dir)

    # Providers sorted by name; ids in the order the registry reported them.
    assert [(row.provider, row.id) for row in rows] == [
        ("dexgem-autoswitch", "gpt-6-sol"),
        ("dexgem-autoswitch", "plain-flash"),
        ("openai-codex", "gpt-6-sol"),
        ("openai-codex", "gpt-6-luna"),
    ]
    assert rows[0] == PiRegistryModel(
        provider="dexgem-autoswitch",
        id="gpt-6-sol",
        name="GPT-6 Sol (auto)",
        context_window=920000,
        reasoning=True,
        thinking_levels=("minimal", "xhigh", "max"),
    )
    assert rows[1] == PiRegistryModel(
        provider="dexgem-autoswitch",
        id="plain-flash",
        name="Plain Flash",
        context_window=131072,
        reasoning=False,
        thinking_levels=("off",),
    )
    # No map: every level except the opt-in xhigh/max.
    assert rows[2].thinking_levels == ("off", "minimal", "low", "medium", "high")
    # Partial map: null removes a level, a named xhigh adds it, max stays absent.
    assert rows[3].thinking_levels == ("off", "low", "medium", "high", "xhigh")
    assert rows[3].name is None
    assert rows[3].context_window is None


def test_context_windows_omit_models_without_a_positive_window(agent_dir, monkeypatch):
    probe = _install(monkeypatch, _response(REGISTRY_MODELS))
    cold_paths = {"models_path": agent_dir / "models.json", "settings_path": agent_dir / "settings.json"}

    # The per-row lookup never waits for a probe: with nothing published it is
    # simply empty, and the probe it started lands on a later row.
    assert pi_context_windows(**cold_paths) == {}
    _await_probe()
    windows = pi_context_windows(**cold_paths)
    assert len(probe.calls) == 1

    assert windows == {
        ("dexgem-autoswitch", "gpt-6-sol"): 920000,
        ("dexgem-autoswitch", "plain-flash"): 131072,
        ("openai-codex", "gpt-6-sol"): 272000,
    }


@pytest.mark.parametrize(
    "stdout",
    [
        "",
        "not json at all\n",
        json.dumps({"id": "someone-else", "success": True, "data": {"models": REGISTRY_MODELS}}) + "\n",
        json.dumps({"id": pi_registry.PI_REGISTRY_QUERY_ID, "success": False, "error": "boom"}) + "\n",
        json.dumps({"id": pi_registry.PI_REGISTRY_QUERY_ID, "success": True, "data": {"models": "nope"}}) + "\n",
        json.dumps({"id": pi_registry.PI_REGISTRY_QUERY_ID, "success": True, "data": None}) + "\n",
    ],
)
def test_unusable_probe_output_yields_no_rows(agent_dir, monkeypatch, stdout):
    _install(monkeypatch, stdout)

    assert _registry(agent_dir) == ()


def test_missing_pi_executable_yields_no_rows_without_probing(agent_dir, monkeypatch):
    probe = _install(monkeypatch, _response(REGISTRY_MODELS))
    monkeypatch.setenv("PI_BIN", str(agent_dir / "no-such-pi"))

    assert _registry(agent_dir) == ()
    assert probe.calls == []


# --- probe invocation ------------------------------------------------------


def test_probe_loads_extensions_against_the_callers_agent_dir_in_isolation(agent_dir, monkeypatch):
    probe = _install(monkeypatch, _response(REGISTRY_MODELS))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", "/somewhere/else/agent")
    monkeypatch.setenv("CODOXEAR_EXTERNAL_DIR", "/real/app/external")
    monkeypatch.setenv("CODEX_WEB_PI_ACTIVE_SESSION_FILE", "/real/app/pi-active-sessions/broker-1.json")
    monkeypatch.setenv("CODEX_WEB_PI_BRIDGE_PID", "1")
    monkeypatch.setenv("CODOXEAR_PROBE_PASSTHROUGH", "kept")

    assert _registry(agent_dir)

    (call,) = probe.calls
    argv, env = call["argv"], call["env"]
    assert argv[0] == os.environ["PI_BIN"]
    assert argv[1:3] == ["--mode", "rpc"]
    assert "--no-session" in argv
    assert "--offline" in argv
    # Extensions are what register virtual providers; the probe must load them.
    assert "--no-extensions" not in argv
    # Pi resolves its agent dir from PI_CODING_AGENT_DIR, so the probe reads
    # the caller's agent dir, never whatever the server process inherited.
    assert env["PI_CODING_AGENT_DIR"] == str(agent_dir)
    assert env["PI_OFFLINE"] == "1"
    assert call["cwd"] == str(agent_dir)
    assert call["timeout"] == pi_registry.PI_REGISTRY_TIMEOUT_SECONDS
    # The bridge extension loaded by the probe gets a throwaway external dir
    # that exists for the probe's lifetime only, and no broker identity.
    assert env["CODOXEAR_EXTERNAL_DIR"] != "/real/app/external"
    assert call["external_dir_existed"] is True
    assert not os.path.exists(env["CODOXEAR_EXTERNAL_DIR"])
    assert "CODEX_WEB_PI_ACTIVE_SESSION_FILE" not in env
    assert "CODEX_WEB_PI_BRIDGE_PID" not in env
    assert env["CODOXEAR_PROBE_PASSTHROUGH"] == "kept"

    # Each probe gets its own external dir.
    _bump_mtime(agent_dir / "models.json")
    assert _registry(agent_dir)
    _await_probe()
    assert len(probe.calls) == 2
    assert probe.calls[1]["env"]["CODOXEAR_EXTERNAL_DIR"] != env["CODOXEAR_EXTERNAL_DIR"]
    assert probe.calls[1]["external_dir_existed"] is True


def test_probe_external_dir_is_removed_when_the_probe_raises(agent_dir, monkeypatch):
    probe = _install(monkeypatch, TimeoutError("pi hung"))

    assert _registry(agent_dir) == ()

    (call,) = probe.calls
    assert call["external_dir_existed"] is True
    assert not os.path.exists(call["env"]["CODOXEAR_EXTERNAL_DIR"])


def test_probe_seam_sends_one_request_line_and_reports_only_clean_exits(tmp_path):
    echo = [sys.executable, "-c", "import sys; sys.stdout.write(sys.stdin.read())"]
    fail = [sys.executable, "-c", "import sys; sys.stdout.write(sys.stdin.read()); sys.exit(3)"]
    env = dict(os.environ)

    stdout = real_run_probe(echo, env=env, cwd=str(tmp_path), timeout=30.0)

    assert stdout is not None and stdout.endswith("\n")
    assert [json.loads(line) for line in stdout.splitlines()] == [
        {"id": pi_registry.PI_REGISTRY_QUERY_ID, "type": "get_available_models"}
    ]
    assert real_run_probe(fail, env=env, cwd=str(tmp_path), timeout=30.0) is None


# --- caching ---------------------------------------------------------------


def test_successful_snapshot_is_reused_until_the_fingerprint_changes(agent_dir, monkeypatch, clock):
    probe = _install(monkeypatch, _response(REGISTRY_MODELS))

    first = _registry(agent_dir)
    assert _registry(agent_dir) == first
    assert len(probe.calls) == 1

    # No timer re-probes a good snapshot: not after a minute, not after a day.
    clock.now += 61
    assert _registry(agent_dir) == first
    clock.now += 24 * 3600
    assert _registry(agent_dir) == first
    assert len(probe.calls) == 1

    # A fingerprint change re-probes off-thread: the caller keeps the answer it
    # already had, and the refreshed snapshot lands on a later call.
    _bump_mtime(agent_dir / "models.json")
    assert _registry(agent_dir) == first
    _await_probe()
    assert len(probe.calls) == 2
    assert _registry(agent_dir) == first
    assert len(probe.calls) == 2


def test_failed_first_probe_is_cached_for_the_failure_ttl(agent_dir, monkeypatch, clock):
    probe = _install(monkeypatch, None, _response(REGISTRY_MODELS))

    assert _registry(agent_dir) == ()
    assert _registry(agent_dir) == ()
    clock.now += pi_registry.PI_REGISTRY_FAILURE_TTL_SECONDS - 1
    assert _registry(agent_dir) == ()
    assert len(probe.calls) == 1

    clock.now += 2
    assert _registry(agent_dir) == ()
    _await_probe()
    assert len(probe.calls) == 2
    assert len(_registry(agent_dir)) == 4
    # The retry succeeded, so the snapshot now stays until the fingerprint moves.
    clock.now += 24 * 3600
    assert len(_registry(agent_dir)) == 4
    assert len(probe.calls) == 2


def test_failed_probe_after_a_success_returns_the_previous_snapshot(agent_dir, monkeypatch, clock):
    probe = _install(monkeypatch, _response(REGISTRY_MODELS), None, RuntimeError("spawn failed"), _response([]))

    good = _registry(agent_dir)
    assert len(good) == 4

    # A fingerprint change is the only thing that re-probes a good snapshot.
    _bump_mtime(agent_dir / "settings.json")
    assert _registry(agent_dir) == good
    _await_probe()
    assert len(probe.calls) == 2
    # The failure is not retried on every call, and the snapshot keeps serving.
    assert _registry(agent_dir) == good
    assert len(probe.calls) == 2

    clock.now += pi_registry.PI_REGISTRY_FAILURE_TTL_SECONDS + 1
    assert _registry(agent_dir) == good
    _await_probe()
    assert len(probe.calls) == 3
    assert _registry(agent_dir) == good

    # A later successful answer replaces the snapshot, even an empty one.
    clock.now += pi_registry.PI_REGISTRY_FAILURE_TTL_SECONDS + 1
    assert _registry(agent_dir) == good
    _await_probe()
    assert len(probe.calls) == 4
    assert _registry(agent_dir) == ()


def test_a_failed_probe_never_serves_another_agent_dirs_snapshot(agent_dir, monkeypatch, clock):
    probe = _install(monkeypatch, _response(REGISTRY_MODELS), None)
    other = agent_dir.parent / "other-agent"
    other.mkdir()

    assert len(_registry(agent_dir)) == 4

    assert _registry(other) == ()
    assert len(probe.calls) == 2
    assert probe.calls[1]["env"]["PI_CODING_AGENT_DIR"] == str(other)


def test_fingerprint_tracks_every_registry_input_and_never_raises(agent_dir, tmp_path):
    def fingerprint() -> tuple:
        return pi_registry_fingerprint(models_path=agent_dir / "models.json", settings_path=agent_dir / "settings.json")

    seen = [fingerprint()]
    assert fingerprint() == seen[0]
    hash(seen[0])

    def assert_changed() -> None:
        current = fingerprint()
        assert current not in seen
        seen.append(current)

    _bump_mtime(agent_dir / "settings.json")
    assert_changed()
    (agent_dir / "auth.json").write_text("{}\n", encoding="utf-8")
    assert_changed()
    (agent_dir / "provider-fallback.json").write_text("{}\n", encoding="utf-8")
    assert_changed()
    (agent_dir / "extensions" / "nested").mkdir(parents=True)
    assert_changed()
    (agent_dir / "extensions" / "nested" / "virtual.ts").write_text("export default () => {}\n", encoding="utf-8")
    assert_changed()
    _bump_mtime(agent_dir / "extensions" / "nested" / "virtual.ts")
    assert_changed()
    (agent_dir / "self-update.json").write_text('{"pi": {"pinned": "1.5.2"}}\n', encoding="utf-8")
    assert_changed()
    (agent_dir / "npm" / "node_modules" / "pi-relay").mkdir(parents=True)
    assert_changed()
    _bump_mtime(Path(os.environ["PI_BIN"]))
    assert_changed()

    missing = tmp_path / "absent" / "agent"
    absent = pi_registry_fingerprint(models_path=missing / "models.json", settings_path=missing / "settings.json")
    hash(absent)
    assert absent != seen[-1]


def test_fingerprint_tracks_models_store_create_same_size_update_and_removal(agent_dir):
    def fingerprint() -> tuple:
        return pi_registry_fingerprint(models_path=agent_dir / "models.json", settings_path=agent_dir / "settings.json")

    store = agent_dir / "models-store.json"
    initial = fingerprint()

    store.write_text('{"plugin-refresh":{"models":[]}}\n', encoding="utf-8")
    created = fingerprint()
    assert created != initial

    size_before = store.stat().st_size
    _bump_mtime(store)
    updated = fingerprint()
    assert store.stat().st_size == size_before
    assert updated != created

    store.unlink()
    removed = fingerprint()
    assert removed != updated
    assert removed == initial


def test_fingerprint_follows_the_launcher_target_of_a_wrapper(agent_dir, tmp_path):
    # A launcher that is not itself the CLI keeps its own stat across a Pi
    # upgrade; the resolved target has to move the fingerprint instead.
    real_cli = tmp_path / "npm-global" / "pi"
    real_cli.parent.mkdir()
    real_cli.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    real_cli.chmod(0o755)
    launcher = tmp_path / "bin" / "pi-wrapper"
    launcher.parent.mkdir(exist_ok=True)
    if launcher.exists() or launcher.is_symlink():
        launcher.unlink()
    launcher.symlink_to(real_cli)
    os.environ["PI_BIN"] = str(launcher)

    before = pi_registry_fingerprint(models_path=agent_dir / "models.json", settings_path=agent_dir / "settings.json")
    _bump_mtime(real_cli)
    after = pi_registry_fingerprint(models_path=agent_dir / "models.json", settings_path=agent_dir / "settings.json")

    assert after != before


def test_registry_signature_tracks_publication_and_degrades_on_a_failure(agent_dir, monkeypatch, clock):
    _install(monkeypatch, _response(REGISTRY_MODELS), None)

    def signature() -> tuple:
        return pi_registry_signature(
            models_path=agent_dir / "models.json", settings_path=agent_dir / "settings.json"
        )

    idle = signature()
    assert signature() == idle

    # A publication changes the signature, and the result settles while healthy.
    _registry(agent_dir)
    _await_probe()
    published = signature()
    assert published != idle
    assert signature() == published

    # The next probe fails: the projection built from it must not be pinned, so
    # the signature advances once per failure retry window.
    _bump_mtime(agent_dir / "settings.json")
    assert _registry(agent_dir)  # serves the stale rows, starts the failing probe
    _await_probe()
    degraded = signature()
    assert degraded != published
    assert signature() == degraded
    clock.now += pi_registry.PI_REGISTRY_FAILURE_TTL_SECONDS + 1
    assert signature() != degraded


def test_projection_built_while_the_first_probe_runs_is_rebuilt_when_it_publishes(agent_dir, monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def slow_probe(argv, *, env, cwd, timeout):
        started.set()
        release.wait(5)
        return _response(REGISTRY_MODELS)

    monkeypatch.setattr(pi_registry, "_run_probe", slow_probe)
    paths = _write_static_config(agent_dir)
    cache: list = [None]

    def read():
        return read_new_session_defaults_cached(
            paths_provider=lambda: paths,
            defaults_reader=read_new_session_defaults,
            default_agent_backend="pi",
            cache_lock=threading.Lock(),
            get_cache=lambda: cache[0],
            set_cache=lambda value: cache.__setitem__(0, value),
        )

    # The probe is a full Pi startup: the first read cannot wait for it and
    # caches the static projection.
    first = read()["backends"]["pi"]
    assert "dexgem-autoswitch" not in first["provider_choices"]

    assert started.wait(5)
    release.set()
    _await_probe()

    # The publication invalidates that cached projection by itself; no
    # fingerprinted file changed.
    second = read()["backends"]["pi"]
    assert second["provider_models"]["dexgem-autoswitch"] == ["gpt-6-sol", "plain-flash"]


def test_cached_new_session_defaults_rebuild_after_a_degraded_probe_recovers(agent_dir, monkeypatch, clock):
    paths = _write_static_config(agent_dir)
    _install(monkeypatch, None, _response(REGISTRY_MODELS))
    cache: list = [None]

    def read():
        return read_new_session_defaults_cached(
            paths_provider=lambda: paths,
            defaults_reader=read_new_session_defaults,
            default_agent_backend="pi",
            cache_lock=threading.Lock(),
            get_cache=lambda: cache[0],
            set_cache=lambda value: cache.__setitem__(0, value),
        )

    degraded = read()["backends"]["pi"]
    assert "dexgem-autoswitch" not in degraded["provider_choices"]
    assert read()["backends"]["pi"] == degraded  # served from cache

    # No fingerprinted file changed; only the failure retry window advanced, so
    # the signature moved and the reader rebuilt — the retry probe then
    # succeeds off-thread.
    clock.now += pi_registry.PI_REGISTRY_FAILURE_TTL_SECONDS + 1
    read()
    _await_probe()
    recovered = read()["backends"]["pi"]

    assert recovered["provider_models"]["dexgem-autoswitch"] == ["gpt-6-sol", "plain-flash"]


def test_launch_defaults_signature_follows_the_registry_fingerprint(agent_dir):
    paths = _launch_paths(agent_dir)
    before = launch_defaults_signature(paths)
    assert launch_defaults_signature(paths) == before
    hash(before)

    # Neither file is one of the configured launch paths.
    (agent_dir / "provider-fallback.json").write_text('{"provider": "dexgem-autoswitch"}\n', encoding="utf-8")
    after_fallback = launch_defaults_signature(paths)
    assert after_fallback != before

    (agent_dir / "extensions").mkdir()
    (agent_dir / "extensions" / "provider-fallback.ts").write_text("export default () => {}\n", encoding="utf-8")
    assert launch_defaults_signature(paths) != after_fallback


def test_launch_defaults_signature_tracks_models_store(agent_dir):
    paths = _launch_paths(agent_dir)
    store = agent_dir / "models-store.json"
    before = launch_defaults_signature(paths)

    store.write_text('{"plugin-refresh":{"models":[]}}\n', encoding="utf-8")
    created = launch_defaults_signature(paths)
    assert created != before

    _bump_mtime(store)
    updated = launch_defaults_signature(paths)
    assert updated != created

    store.unlink()
    assert launch_defaults_signature(paths) == before


def test_models_store_changes_refresh_defaults_and_context_once_and_removal_invalidates(agent_dir, monkeypatch):
    paths = _write_static_config(agent_dir)
    probe = _install(monkeypatch, _response(REGISTRY_MODELS))
    context_paths = {"models_path": agent_dir / "models.json", "settings_path": agent_dir / "settings.json"}

    initial = read_pi_launch_defaults(paths)
    assert len(probe.calls) == 1
    assert initial["provider_models"]["dexgem-autoswitch"] == ["gpt-6-sol", "plain-flash"]

    # Polling with no catalog change starts no extra probe.
    for _ in range(3):
        assert read_pi_launch_defaults(paths)["provider_models"] == initial["provider_models"]
        assert pi_context_windows(**context_paths)[("dexgem-autoswitch", "gpt-6-sol")] == 920000
    assert len(probe.calls) == 1

    # From here on use a gated probe so concurrent defaults/context lookups
    # after a store change are observed while the refresh is in flight.
    gated_outputs = [_response(STORE_REFRESH_ROWS_A), _response(STORE_REFRESH_ROWS_B), _response(REGISTRY_MODELS)]
    gated_calls = []
    started_events = [threading.Event() for _ in gated_outputs]
    release_events = [threading.Event() for _ in gated_outputs]

    def gated_probe(argv, *, env, cwd, timeout):
        index = len(gated_calls)
        gated_calls.append({"argv": list(argv), "env": dict(env), "cwd": cwd, "timeout": timeout})
        started_events[index].set()
        release_events[index].wait(5)
        return gated_outputs[index]

    monkeypatch.setattr(pi_registry, "_run_probe", gated_probe)

    store = agent_dir / "models-store.json"
    store.write_text('{"plugin-refresh":{"models":[1]}}\n', encoding="utf-8")

    # The first defaults lookup after a store change serves the last snapshot
    # and starts one refresh; a context lookup joins it instead of re-probing.
    stale = read_pi_launch_defaults(paths)
    assert stale["provider_models"] == initial["provider_models"]
    assert started_events[0].wait(5)
    assert pi_context_windows(**context_paths)[("dexgem-autoswitch", "gpt-6-sol")] == 920000
    assert len(gated_calls) == 1
    release_events[0].set()
    _await_probe()

    refreshed_a = read_pi_launch_defaults(paths)
    assert refreshed_a["provider_models"]["plugin-refresh"] == ["plugin-alpha", "plugin-beta"]
    assert refreshed_a["reasoning_efforts_by_model"]["plugin-refresh/plugin-alpha"] == ["minimal", "xhigh"]
    windows_a = pi_context_windows(**context_paths)
    assert windows_a[("plugin-refresh", "plugin-alpha")] == 640000
    assert windows_a[("plugin-refresh", "plugin-beta")] == 131072
    assert len(gated_calls) == 1

    # A same-size store rewrite with a new mtime is a catalog change too.
    size_before = store.stat().st_size
    store.write_text('{"plugin-refresh":{"models":[2]}}\n', encoding="utf-8")
    _bump_mtime(store)
    assert store.stat().st_size == size_before

    stale_b = read_pi_launch_defaults(paths)
    assert stale_b["provider_models"] == refreshed_a["provider_models"]
    assert started_events[1].wait(5)
    assert len(gated_calls) == 2
    release_events[1].set()
    _await_probe()

    refreshed_b = read_pi_launch_defaults(paths)
    assert refreshed_b["provider_models"]["plugin-refresh"] == ["plugin-alpha"]
    assert refreshed_b["reasoning_efforts_by_model"]["plugin-refresh/plugin-alpha"] == ["low", "high"]
    assert pi_context_windows(**context_paths)[("plugin-refresh", "plugin-alpha")] == 900000
    assert len(gated_calls) == 2

    # Removing the store invalidates the cached catalog as well.
    store.unlink()
    stale_removed = pi_context_windows(**context_paths)
    assert stale_removed[("plugin-refresh", "plugin-alpha")] == 900000
    assert started_events[2].wait(5)
    assert len(gated_calls) == 3
    release_events[2].set()
    _await_probe()

    removed = read_pi_launch_defaults(paths)
    assert "plugin-refresh" not in removed["provider_models"]
    windows_removed = pi_context_windows(**context_paths)
    assert ("plugin-refresh", "plugin-alpha") not in windows_removed
    assert windows_removed[("dexgem-autoswitch", "gpt-6-sol")] == 920000
    assert len(gated_calls) == 3

    # Healthy polls after removal stay idle.
    for _ in range(3):
        assert read_pi_launch_defaults(paths)["provider_models"] == removed["provider_models"]
        assert pi_context_windows(**context_paths) == windows_removed
    assert len(gated_calls) == 3


def test_failed_probe_after_models_store_change_keeps_last_rows_and_recovers(agent_dir, monkeypatch, clock):
    paths = _write_static_config(agent_dir)
    probe = _install(
        monkeypatch,
        _response(REGISTRY_MODELS),
        None,
        _response(STORE_REFRESH_ROWS_A),
    )
    context_paths = {"models_path": agent_dir / "models.json", "settings_path": agent_dir / "settings.json"}

    good = read_pi_launch_defaults(paths)
    assert len(probe.calls) == 1
    assert pi_context_windows(**context_paths)[("dexgem-autoswitch", "gpt-6-sol")] == 920000

    store = agent_dir / "models-store.json"
    store.write_text('{"plugin-refresh":{"models":[]}}\n', encoding="utf-8")
    # The failing refresh serves the last good rows while the probe runs.
    assert read_pi_launch_defaults(paths)["provider_models"] == good["provider_models"]
    _await_probe()

    # Failure is cached for the retry window; last good rows keep serving.
    for _ in range(2):
        assert read_pi_launch_defaults(paths)["provider_models"] == good["provider_models"]
        assert pi_context_windows(**context_paths)[("dexgem-autoswitch", "gpt-6-sol")] == 920000
    assert len(probe.calls) == 2

    clock.now += pi_registry.PI_REGISTRY_FAILURE_TTL_SECONDS + 1
    stale = read_pi_launch_defaults(paths)
    assert stale["provider_models"] == good["provider_models"]
    _await_probe()

    recovered = read_pi_launch_defaults(paths)
    assert recovered["provider_models"]["plugin-refresh"] == ["plugin-alpha", "plugin-beta"]
    assert recovered["reasoning_efforts_by_model"]["plugin-refresh/plugin-alpha"] == ["minimal", "xhigh"]
    assert pi_context_windows(**context_paths)[("plugin-refresh", "plugin-alpha")] == 640000
    assert len(probe.calls) == 3


# --- launch defaults -------------------------------------------------------


STATIC_MODELS = {
    "providers": {
        "macaron": {"models": [{"id": "gpt-5.4", "reasoning": True}, {"id": "plain", "reasoning": False}]},
        "litellm": {"models": [{"id": "gpt-5.4"}, {"id": "smart", "reasoningEfforts": ["low", "high"]}]},
    }
}
STATIC_AUTH = {
    "openai-codex": {"type": "oauth", "access": "abc", "refresh": "def"},
    "ignore-me": {"type": "apikey"},
}


def _write_static_config(agent_dir: Path) -> LaunchConfigPaths:
    paths = _launch_paths(agent_dir)
    paths.pi_settings_path.write_text('{"defaultProvider":"macaron","defaultModel":"gpt-5.4"}\n', encoding="utf-8")
    paths.pi_models_path.write_text(json.dumps(STATIC_MODELS) + "\n", encoding="utf-8")
    paths.pi_auth_path.write_text(json.dumps(STATIC_AUTH) + "\n", encoding="utf-8")
    return paths


STATIC_PROJECTION = {
    "agent_backend": "pi",
    "model_provider": "macaron",
    "preferred_auth_method": None,
    "provider_choice": "macaron",
    # models.json order, then logged-in oauth providers with no declared models.
    "provider_choices": ["macaron", "litellm", "openai-codex"],
    "model": "gpt-5.4",
    "models": ["gpt-5.4", "plain", "smart"],
    "provider_models": {"macaron": ["gpt-5.4", "plain"], "litellm": ["smart"]},
    "reasoning_effort": "high",
    "reasoning_efforts": ["off", "minimal", "low", "medium", "high", "xhigh", "max"],
    "reasoning_efforts_by_model": {
        "gpt-5.4": ["off", "minimal", "low", "medium", "high", "xhigh", "max"],
        "macaron/gpt-5.4": ["off", "minimal", "low", "medium", "high", "xhigh", "max"],
        "plain": ["off"],
        "macaron/plain": ["off"],
        "smart": ["low", "high"],
        "litellm/smart": ["low", "high"],
    },
    "service_tier": None,
    "supports_fast": False,
}


def test_launch_defaults_without_registry_rows_are_the_static_projection(agent_dir, monkeypatch):
    paths = _write_static_config(agent_dir)
    probe = _install(monkeypatch, _response(REGISTRY_MODELS))

    assert read_pi_launch_defaults(paths, registry_models=()) == STATIC_PROJECTION
    # Injected rows are used as given; the probe is not consulted.
    assert probe.calls == []


def test_launch_defaults_degrade_to_the_static_projection_when_the_probe_fails(agent_dir, monkeypatch):
    paths = _write_static_config(agent_dir)
    probe = _install(monkeypatch, None)

    assert read_pi_launch_defaults(paths) == STATIC_PROJECTION
    assert len(probe.calls) == 1


def test_launch_defaults_use_the_registry_as_the_catalog(agent_dir, monkeypatch):
    paths = _write_static_config(agent_dir)
    paths.pi_settings_path.write_text(
        '{"defaultProvider":"dexgem-autoswitch","defaultModel":"gpt-6-sol"}\n', encoding="utf-8"
    )
    probe = _install(monkeypatch, _response(REGISTRY_MODELS))

    defaults = read_pi_launch_defaults(paths)

    assert len(probe.calls) == 1
    assert defaults["provider_choices"] == ["dexgem-autoswitch", "openai-codex"]
    # Every provider keeps its own full list, including an id two providers share.
    assert defaults["provider_models"] == {
        "dexgem-autoswitch": ["gpt-6-sol", "plain-flash"],
        "openai-codex": ["gpt-6-sol", "gpt-6-luna"],
    }
    assert defaults["models"] == ["gpt-6-sol", "plain-flash", "gpt-6-luna"]
    assert defaults["reasoning_efforts_by_model"] == {
        # No bare "gpt-6-sol" key: two providers serve that id, so a
        # provider-less lookup could not name one set of levels.
        "dexgem-autoswitch/gpt-6-sol": ["minimal", "xhigh", "max"],
        "plain-flash": ["off"],
        "dexgem-autoswitch/plain-flash": ["off"],
        "openai-codex/gpt-6-sol": ["off", "minimal", "low", "medium", "high"],
        "gpt-6-luna": ["off", "low", "medium", "high", "xhigh"],
        "openai-codex/gpt-6-luna": ["off", "low", "medium", "high", "xhigh"],
    }
    assert defaults["model_provider"] == "dexgem-autoswitch"
    assert defaults["provider_choice"] == "dexgem-autoswitch"
    assert defaults["model"] == "gpt-6-sol"
    # "high" is not a level of the configured virtual model.
    assert defaults["reasoning_efforts"] == ["minimal", "xhigh", "max"]
    assert defaults["reasoning_effort"] == "minimal"
    assert set(defaults) == set(STATIC_PROJECTION)


def test_injected_registry_rows_keep_a_configured_provider_and_model_absent_from_them(agent_dir):
    paths = _write_static_config(agent_dir)
    rows = [
        PiRegistryModel("virtual-test", "v-one", "V One", 500000, True, ("minimal", "xhigh", "max")),
        PiRegistryModel("virtual-test", "v-two", None, None, False, ("off",)),
    ]

    defaults = read_pi_launch_defaults(paths, registry_models=rows)

    assert defaults["provider_choices"] == ["macaron", "virtual-test"]
    assert defaults["models"] == ["gpt-5.4", "v-one", "v-two"]
    assert defaults["provider_models"] == {"virtual-test": ["v-one", "v-two"]}
    assert defaults["reasoning_efforts_by_model"] == {
        "v-one": ["minimal", "xhigh", "max"],
        "virtual-test/v-one": ["minimal", "xhigh", "max"],
        "v-two": ["off"],
        "virtual-test/v-two": ["off"],
    }
    assert (defaults["model_provider"], defaults["model"]) == ("macaron", "gpt-5.4")
    assert defaults["reasoning_effort"] == "high"
    assert defaults["reasoning_efforts"] == ["off", "minimal", "low", "medium", "high", "xhigh", "max"]


def test_new_session_defaults_and_effort_validation_see_the_virtual_provider(agent_dir, monkeypatch):
    paths = _write_static_config(agent_dir)
    _install(monkeypatch, _response(REGISTRY_MODELS))

    pi_defaults = read_new_session_defaults(paths, default_agent_backend="pi")["backends"]["pi"]

    assert "dexgem-autoswitch" in pi_defaults["provider_choices"]
    assert pi_defaults["provider_models"]["dexgem-autoswitch"] == ["gpt-6-sol", "plain-flash"]
    efforts = pi_defaults["reasoning_efforts_by_model"]
    assert (
        normalize_requested_pi_reasoning_effort(
            "xhigh", model_provider="dexgem-autoswitch", model="gpt-6-sol", reasoning_efforts_by_model=efforts
        )
        == "xhigh"
    )
    with pytest.raises(ValueError, match="minimal, xhigh, max"):
        normalize_requested_pi_reasoning_effort(
            "high", model_provider="dexgem-autoswitch", model="gpt-6-sol", reasoning_efforts_by_model=efforts
        )


# --- context windows -------------------------------------------------------


def _use_default_agent_dir(monkeypatch: pytest.MonkeyPatch, agent_dir: Path) -> None:
    # The backend home decides the default models.json / settings.json paths.
    monkeypatch.setenv("PI_HOME", str(agent_dir.parent))


def test_context_window_comes_from_the_registry_for_a_provider_absent_from_models_json(agent_dir, monkeypatch):
    _use_default_agent_dir(monkeypatch, agent_dir)
    probe = _install(monkeypatch, _response(REGISTRY_MODELS))
    _registry(agent_dir)  # warm the snapshot; the per-row path never waits

    assert pi_model_context_window("dexgem-autoswitch", "gpt-6-sol") == 920000
    assert pi_model_context_window("dexgem-autoswitch", "unknown-model") is None
    assert pi_model_context_window("openai-codex", "gpt-6-luna") is None
    # One probe answers every lookup, and it ran against the default agent dir.
    assert len(probe.calls) == 1
    assert probe.calls[0]["env"]["PI_CODING_AGENT_DIR"] == str(agent_dir)


def test_models_json_window_wins_without_consulting_the_registry(agent_dir, monkeypatch):
    _use_default_agent_dir(monkeypatch, agent_dir)
    (agent_dir / "models.json").write_text(
        json.dumps({"providers": {"dexgem-autoswitch": {"models": [{"id": "gpt-6-sol", "contextWindow": 111000}]}}}),
        encoding="utf-8",
    )
    probe = _install(monkeypatch, _response(REGISTRY_MODELS))

    assert pi_model_context_window("dexgem-autoswitch", "gpt-6-sol") == 111000
    assert probe.calls == []


def test_token_update_uses_the_registry_window_of_a_virtual_model(agent_dir, monkeypatch):
    _use_default_agent_dir(monkeypatch, agent_dir)
    (agent_dir / "settings.json").write_text('{"compaction":{"reserveTokens":20000}}\n', encoding="utf-8")
    _install(monkeypatch, _response(REGISTRY_MODELS))
    _registry(agent_dir)  # warm the snapshot; the per-row path never waits
    row = {
        "type": "message",
        "timestamp": "2026-12-05T03:10:25.343Z",
        "message": {
            "role": "assistant",
            "provider": "dexgem-autoswitch",
            "model": "gpt-6-sol",
            "usage": {"totalTokens": 100000},
            "content": [{"type": "text", "text": "done"}],
        },
    }

    token = pi_token_update(row)

    assert token is not None
    assert token["context_window"] == 920000
    assert token["max_input_tokens"] == 900000
    assert token["tokens_remaining"] == 800000
