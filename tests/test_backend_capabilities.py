from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

import pytest

from codoxear.agent_backend import SUPPORTED_AGENT_BACKENDS, get_agent_backend, normalize_agent_backend
from codoxear.launch_config import LaunchConfigPaths, read_new_session_defaults
from codoxear.rollout_chat_events import _single_chat_event


def test_capabilities_describe_adapter_protocols():
    expected = {
        "pi": ("session_flag", "deferred_first_assistant", "pi_usage", "log_scan", "bridge", True),
        "codex": ("subcommand", "eager", "codex_token_count", "log_scan", "app_server", True),
        "cc": ("resume_flag", "eager", "cc_usage", "cc_turn", "tui_command", True),
        "oar": ("unsupported", "unknown", "none", "control", "none", True),
    }
    for name, values in expected.items():
        caps = get_agent_backend(name).capabilities
        assert (caps.resume_style, caps.log_creation, caps.token_model, caps.idle_source,
                caps.name_projection, caps.exposed_in_ui) == values
        assert caps.send_verdict_arms is (name != "oar")
        with pytest.raises(FrozenInstanceError):
            caps.exposed_in_ui = False
    assert normalize_agent_backend(" OAR ") == "oar"
    assert get_agent_backend("oar").cli_bin({}) == "node"
    assert get_agent_backend("oar").sessions_dir().parts[-2:] == ("sessions", "oar")
    assert get_agent_backend("oar").capabilities.transcript_row_types == ("oar_event", "oar_error")
    # oar_event rows without a body produce no chat event
    assert _single_chat_event({"type": "oar_event"}) is None
    # oar_event rows with a text_delta body produce an assistant event
    assert _single_chat_event({"type": "oar_event", "seq": 1, "ts": 1.0, "body": {"kind": "text_delta", "text": "hello"}}) == {"role": "assistant", "text": "hello", "ts": 1.0, "message_id": "oar-1"}


def test_launch_defaults_publish_only_exposed_backend_metadata(tmp_path: Path):
    paths = LaunchConfigPaths(*(tmp_path / name for name in ("codex", "cache", "pi", "models", "auth", "cc")))
    with patch("codoxear.launch_config.read_pi_launch_defaults", return_value={}):
        defaults = read_new_session_defaults(paths, default_agent_backend="pi")
    metadata = defaults["backend_metadata"]
    assert [item["name"] for item in metadata] == [name for name in SUPPORTED_AGENT_BACKENDS if get_agent_backend(name).capabilities.exposed_in_ui]
    assert [(item["display_name"], item["logo_path"]) for item in metadata] == [
        ("Pi", "/static/logos/pi.svg"), ("Codex", "/static/logos/codex.svg"),
        ("Claude", "/static/logos/cc.svg"), ("OAR", "/static/logos/oar.svg")]
    assert set(defaults["backends"]) == {"pi", "codex", "cc", "oar"}


def test_oar_launch_defaults_are_headless_and_providerless(tmp_path: Path):
    paths = LaunchConfigPaths(*(tmp_path / name for name in ("codex", "cache", "pi", "models", "auth", "cc")))
    with patch("codoxear.launch_config.read_pi_launch_defaults", return_value={}):
        defaults = read_new_session_defaults(paths, default_agent_backend="pi")
    assert defaults["default_backend"] == "pi"
    assert {"name": "oar", "display_name": "OAR", "logo_path": "/static/logos/oar.svg"} in defaults["backend_metadata"]
    assert "oar" not in defaults.get("warnings", {})
    assert defaults["backends"]["oar"] == {
        "agent_backend": "oar", "provider_choices": [], "reasoning_efforts": [],
        "supports_fast": False, "supports_tmux": False, "oar_runtime": "antigravity",
    }


def test_send_verdict_latch_respects_backend_capability(tmp_path: Path):
    from codoxear.broker_turn_state import State, arm_send_latch

    for backend, expected in (("pi", "send-1"), ("codex", "send-1"), ("cc", "send-1"), ("oar", None)):
        state = State(codex_pid=1, pty_master_fd=1, cwd=str(tmp_path), start_ts=0,
                      codex_home=tmp_path, sessions_dir=tmp_path, agent_backend=backend)
        arm_send_latch(state, send_id="send-1", text="hello", prev_busy=False, prev_turn_open=False)
        assert state.send_latch_id == expected
