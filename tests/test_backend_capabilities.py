from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

import pytest

from codoxear.agent_backend import AGENT_BACKENDS, DEFAULT_AGENT_BACKEND, SUPPORTED_AGENT_BACKENDS, get_agent_backend, normalize_agent_backend
from codoxear.launch_config import LaunchConfigPaths, read_new_session_defaults
from codoxear.rollout_chat_events import _single_chat_event


def test_backend_registry_is_exactly_pi_and_oar():
    assert SUPPORTED_AGENT_BACKENDS == ("pi", "oar")
    assert DEFAULT_AGENT_BACKEND == "pi"
    assert tuple(AGENT_BACKENDS) == ("pi", "oar")
    assert normalize_agent_backend(" OAR ") == "oar"
    assert normalize_agent_backend(None) == "pi"
    for legacy in ("codex", "cc", " CODEX ", " Cc "):
        with pytest.raises(ValueError):
            normalize_agent_backend(legacy)
    for name, values in {
        "pi": ("session_flag", "deferred_first_assistant", "pi_usage", "log_scan", "bridge", True),
        "oar": ("unsupported", "unknown", "none", "control", "none", True),
    }.items():
        caps = get_agent_backend(name).capabilities
        assert (caps.resume_style, caps.log_creation, caps.token_model, caps.idle_source,
                caps.name_projection, caps.exposed_in_ui) == values
        assert caps.send_verdict_arms is (name == "pi")
        with pytest.raises(FrozenInstanceError):
            caps.exposed_in_ui = False
    assert get_agent_backend("oar").cli_bin({}) == "node"
    assert get_agent_backend("oar").sessions_dir().parts[-2:] == ("sessions", "oar")
    assert get_agent_backend("oar").capabilities.transcript_row_types == ("oar_event", "oar_error")
    assert _single_chat_event({"type": "oar_event"}) is None
    assert _single_chat_event({"type": "oar_event", "seq": 1, "ts": 1.0, "body": {"kind": "text_delta", "text": "hello"}}) == {"role": "assistant", "text": "hello", "ts": 1.0, "message_id": "oar-1"}


def _paths(tmp_path: Path) -> LaunchConfigPaths:
    return LaunchConfigPaths(
        pi_settings_path=tmp_path / "settings.json",
        pi_models_path=tmp_path / "models.json",
        pi_auth_path=tmp_path / "auth.json",
    )


def test_launch_defaults_publish_only_pi_and_oar_metadata(tmp_path: Path):
    with patch("codoxear.launch_config.read_pi_launch_defaults", return_value={}):
        defaults = read_new_session_defaults(_paths(tmp_path), default_agent_backend="pi")
    assert defaults["default_backend"] == "pi"
    assert set(defaults["backends"]) == {"pi", "oar"}
    assert defaults["backend_metadata"] == [
        {"name": "pi", "display_name": "Pi", "logo_path": "/static/logos/pi.svg"},
        {"name": "oar", "display_name": "OAR", "logo_path": "/static/logos/oar.svg"},
    ]


def test_oar_launch_defaults_are_headless_and_providerless(tmp_path: Path):
    with patch("codoxear.launch_config.read_pi_launch_defaults", return_value={}):
        defaults = read_new_session_defaults(_paths(tmp_path), default_agent_backend="pi")
    assert "oar" not in defaults.get("warnings", {})
    oar = defaults["backends"]["oar"]
    assert oar["agent_backend"] == "oar"
    assert oar["provider_choices"] == []
    assert oar["reasoning_efforts"] == []
    assert oar["supports_fast"] is False
    assert oar["supports_tmux"] is False
    assert {row["id"] for row in oar["oar_runtimes"]} == {
        "antigravity", "claude", "codex", "codebuddy", "dsh", "grok", "kimi", "opencode", "qoder", "qwen",
    }


def test_send_verdict_latch_respects_backend_capability(tmp_path: Path):
    from codoxear.broker_turn_state import State, arm_send_latch

    for backend, expected in (("pi", "send-1"), ("oar", None)):
        state = State(codex_pid=1, pty_master_fd=1, cwd=str(tmp_path), start_ts=0,
                      codex_home=tmp_path, sessions_dir=tmp_path, agent_backend=backend)
        arm_send_latch(state, send_id="send-1", text="hello", prev_busy=False, prev_turn_open=False)
        assert state.send_latch_id == expected
