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
        "oar": ("unsupported", "unknown", "none", "control", "none", False),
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
    assert get_agent_backend("oar").sessions_dir().parts[-2:] == ("oar", "sessions")
    assert get_agent_backend("oar").capabilities.transcript_row_types == ("oar_event",)
    with pytest.raises(NotImplementedError, match="OAR transcript projection"):
        _single_chat_event({"type": "oar_event"})


def test_launch_defaults_publish_only_exposed_backend_metadata(tmp_path: Path):
    paths = LaunchConfigPaths(*(tmp_path / name for name in ("codex", "cache", "pi", "models", "auth", "cc")))
    with patch("codoxear.launch_config.read_pi_launch_defaults", return_value={}):
        defaults = read_new_session_defaults(paths, default_agent_backend="pi")
    metadata = defaults["backend_metadata"]
    assert [item["name"] for item in metadata] == [name for name in SUPPORTED_AGENT_BACKENDS if get_agent_backend(name).capabilities.exposed_in_ui]
    assert [(item["display_name"], item["logo_path"]) for item in metadata] == [
        ("Pi", "/static/logos/pi.svg"), ("Codex", "/static/logos/codex.svg"), ("Claude", "/static/logos/cc.svg")]
    assert set(defaults["backends"]) == {"pi", "codex", "cc"}
