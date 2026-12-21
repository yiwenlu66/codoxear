"""Behavioral launch-default tests for the Pi and OAR backends."""

import json
import os
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from codoxear.launch_config import LaunchConfigPaths
from codoxear.launch_config import normalize_requested_model_provider
from codoxear.launch_config import normalize_requested_pi_reasoning_effort
from codoxear.launch_config import read_new_session_defaults
from codoxear.launch_config import read_pi_launch_defaults
from codoxear.launch_defaults_runtime import read_new_session_defaults_cached

DEFAULT_AGENT_BACKEND = "pi"


def _paths_for(root: Path) -> LaunchConfigPaths:
    return LaunchConfigPaths(
        pi_settings_path=root / "pi-settings.json",
        pi_models_path=root / "pi-models.json",
        pi_auth_path=root / "pi-auth.json",
    )


class TestLaunchDefaults(unittest.TestCase):
    def test_read_new_session_defaults_cache_uses_config_signatures(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            paths = _paths_for(root)
            paths.pi_settings_path.write_text('{"defaultModel":"a"}\n', encoding="utf-8")
            calls = {"n": 0}

            def fake_read(_paths, *, default_agent_backend: str):
                calls["n"] += 1
                return {"default_backend": default_agent_backend, "call": calls["n"], "backends": {}}

            cache_box: list = [None]
            cache_lock = threading.Lock()
            kwargs = dict(
                paths_provider=lambda: paths,
                defaults_reader=fake_read,
                default_agent_backend=DEFAULT_AGENT_BACKEND,
                cache_lock=cache_lock,
                get_cache=lambda: cache_box[0],
                set_cache=lambda value: cache_box.__setitem__(0, value),
            )
            first = read_new_session_defaults_cached(**kwargs)
            first["mutated"] = True
            second = read_new_session_defaults_cached(**kwargs)
            self.assertEqual(calls["n"], 1)
            self.assertNotIn("mutated", second)

            paths.pi_settings_path.write_text('{"defaultModel":"b"}\n', encoding="utf-8")
            future = time.time() + 2
            os.utime(paths.pi_settings_path, (future, future))
            third = read_new_session_defaults_cached(**kwargs)
            self.assertEqual(calls["n"], 2)
            self.assertEqual(third["call"], 2)

    def test_normalize_requested_model_provider_rejects_unknown_value(self) -> None:
        with self.assertRaisesRegex(ValueError, "model_provider must be one of openai, right"):
            normalize_requested_model_provider("bytecat", allowed={"openai", "right"})

    def test_read_pi_launch_defaults_reads_provider_model_and_thinking(self) -> None:
        with TemporaryDirectory() as td:
            paths = _paths_for(Path(td))
            paths.pi_settings_path.write_text(
                '{"defaultProvider":"macaron","defaultModel":"gpt-5.4","defaultThinkingLevel":"medium"}\n',
                encoding="utf-8",
            )
            paths.pi_models_path.write_text(
                '{"providers":{"macaron":{"models":[{"id":"gpt-5.4"},{"id":"gpt-5.4-mini"}]}}}\n',
                encoding="utf-8",
            )
            defaults = read_pi_launch_defaults(paths, registry_models=())
        self.assertEqual(defaults["provider_choice"], "macaron")
        self.assertEqual(defaults["model"], "gpt-5.4")
        self.assertEqual(defaults["reasoning_effort"], "high")
        self.assertEqual(defaults["provider_choices"], ["macaron"])
        self.assertEqual(defaults["models"], ["gpt-5.4", "gpt-5.4-mini"])
        self.assertFalse(defaults["supports_fast"])

    def test_read_pi_launch_defaults_reports_model_specific_reasoning_efforts(self) -> None:
        with TemporaryDirectory() as td:
            paths = _paths_for(Path(td))
            paths.pi_settings_path.write_text('{"defaultProvider":"macaron","defaultModel":"plain"}\n', encoding="utf-8")
            paths.pi_models_path.write_text(
                '{"providers":{"macaron":{"models":[{"id":"plain","reasoning":false},{"id":"smart","reasoningEfforts":["low","high"]}]}}}\n',
                encoding="utf-8",
            )
            defaults = read_pi_launch_defaults(paths, registry_models=())
        self.assertEqual(defaults["reasoning_effort"], "off")
        self.assertEqual(defaults["reasoning_efforts"], ["off"])
        self.assertEqual(defaults["reasoning_efforts_by_model"]["macaron/plain"], ["off"])
        self.assertEqual(defaults["reasoning_efforts_by_model"]["macaron/smart"], ["low", "high"])

    def test_normalize_requested_pi_reasoning_effort_rejects_unsupported_model_effort(self) -> None:
        with TemporaryDirectory() as td:
            paths = _paths_for(Path(td))
            paths.pi_models_path.write_text('{"providers":{"macaron":{"models":[{"id":"plain","reasoning":false}]}}}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must be one of off for Pi model plain"):
                normalize_requested_pi_reasoning_effort("high", model_provider="macaron", model="plain", paths=paths)
            self.assertEqual(normalize_requested_pi_reasoning_effort("off", model_provider="macaron", model="plain", paths=paths), "off")

    def test_normalize_requested_pi_reasoning_effort_allows_model_fallback_for_valid_pi_levels(self) -> None:
        efforts = {
            "antigravity-acp/gemini-4-neon": ["low", "medium", "high"],
            "macaron/plain": ["off"],
        }
        self.assertEqual(
            normalize_requested_pi_reasoning_effort(
                "xhigh",
                model_provider="antigravity-acp",
                model="gemini-4-neon",
                reasoning_efforts_by_model=efforts,
                allow_model_fallback=True,
            ),
            "xhigh",
        )
        self.assertEqual(
            normalize_requested_pi_reasoning_effort(
                "high",
                model_provider="macaron",
                model="plain",
                reasoning_efforts_by_model=efforts,
                allow_model_fallback=True,
            ),
            "high",
        )
        with self.assertRaisesRegex(ValueError, "must be one of off, minimal, low, medium, high, xhigh, max"):
            normalize_requested_pi_reasoning_effort(
                "bogus",
                model_provider="antigravity-acp",
                model="gemini-4-neon",
                reasoning_efforts_by_model=efforts,
                allow_model_fallback=True,
            )

    def test_read_new_session_defaults_includes_only_registered_backends(self) -> None:
        with TemporaryDirectory() as td:
            paths = _paths_for(Path(td))
            paths.pi_settings_path.write_text('{"defaultProvider":"macaron","defaultModel":"gpt-5.4"}\n', encoding="utf-8")
            paths.pi_models_path.write_text('{"providers":{"macaron":{"models":[{"id":"gpt-5.4"}]}}}\n', encoding="utf-8")
            defaults = read_new_session_defaults(paths, default_agent_backend=DEFAULT_AGENT_BACKEND)
        self.assertEqual(defaults["default_backend"], "pi")
        self.assertEqual(set(defaults["backends"]), {"pi", "oar"})
        self.assertEqual(defaults["backends"]["pi"]["provider_choice"], "macaron")
        self.assertNotIn("warnings", defaults)

    def test_read_new_session_defaults_fails_soft_for_malformed_pi_config(self) -> None:
        with TemporaryDirectory() as td:
            paths = _paths_for(Path(td))
            paths.pi_settings_path.write_text("{bad json\n", encoding="utf-8")
            paths.pi_models_path.write_text('{"providers": {}}\n', encoding="utf-8")
            defaults = read_new_session_defaults(paths, default_agent_backend=DEFAULT_AGENT_BACKEND)
        self.assertEqual(set(defaults["backends"]), {"pi", "oar"})
        self.assertEqual(set(defaults["warnings"]), {"pi"})
        self.assertEqual(defaults["backends"]["pi"]["provider_choices"], [])
        self.assertEqual(defaults["backends"]["pi"]["reasoning_effort"], "high")

    def test_read_new_session_defaults_fails_soft_for_malformed_pi_models(self) -> None:
        with TemporaryDirectory() as td:
            paths = _paths_for(Path(td))
            paths.pi_models_path.write_text("{bad json\n", encoding="utf-8")
            defaults = read_new_session_defaults(paths, default_agent_backend=DEFAULT_AGENT_BACKEND)
        self.assertEqual(set(defaults["backends"]), {"pi", "oar"})
        self.assertEqual(set(defaults["warnings"]), {"pi"})
        self.assertEqual(defaults["backends"]["pi"]["reasoning_efforts_by_model"], {})

    def test_read_pi_launch_defaults_includes_logged_in_oauth_providers(self) -> None:
        with TemporaryDirectory() as td:
            paths = _paths_for(Path(td))
            paths.pi_settings_path.write_text('{"defaultProvider":"macaron","defaultModel":"gpt-5.4"}\n', encoding="utf-8")
            paths.pi_models_path.write_text('{"providers":{"macaron":{"models":[{"id":"gpt-5.4"}]}}}\n', encoding="utf-8")
            paths.pi_auth_path.write_text(
                '{"openai-codex":{"type":"oauth","access":"abc","refresh":"def"},"ignore-me":{"type":"apikey"}}\n',
                encoding="utf-8",
            )
            defaults = read_pi_launch_defaults(paths, registry_models=())
        self.assertEqual(defaults["provider_choices"], ["macaron", "openai-codex"])


def test_oar_runtime_availability_is_fast_executable_lookup(tmp_path, monkeypatch):
    from codoxear.agent_backend import get_agent_backend
    from codoxear.agent_backend.oar import OAR_SUPPORTED_RUNTIMES

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.delenv("OAR_ANTIGRAVITY_BIN", raising=False)
    backend = get_agent_backend("oar")
    empty = backend.read_launch_defaults(None)
    assert [row["id"] for row in empty["oar_runtimes"]] == list(OAR_SUPPORTED_RUNTIMES)
    assert not any(row["available"] for row in empty["oar_runtimes"])
    assert empty["oar_runtime"] == "antigravity"

    for binary in (tmp_path / "bin/codex", tmp_path / ".local/bin/claude", tmp_path / "bin/qwen"):
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.write_text("#!/bin/sh\nexit 99\n")
        binary.chmod(0o755)
    defaults = backend.fallback_launch_defaults()
    assert [row["id"] for row in defaults["oar_runtimes"]][:3] == ["claude", "codex", "qwen"]
    assert [row["id"] for row in defaults["oar_runtimes"]][3:] == [
        "antigravity", "codebuddy", "dsh", "grok", "kimi", "opencode", "qoder"]
    assert [row["available"] for row in defaults["oar_runtimes"]] == [True] * 3 + [False] * 7
    assert defaults["oar_runtime"] == "claude"
    assert defaults["oar_runtimes"][0]["label"] == "Claude Code"


def test_oar_antigravity_override_requires_an_executable(tmp_path, monkeypatch):
    from codoxear.agent_backend import get_agent_backend

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setenv("OAR_ANTIGRAVITY_BIN", "~/custom-agy")
    binary = tmp_path / "custom-agy"
    binary.write_text("#!/bin/sh\nexit 99\n")
    backend = get_agent_backend("oar")
    assert not backend.read_launch_defaults(None)["oar_runtimes"][0]["available"]
    binary.chmod(0o755)
    defaults = backend.read_launch_defaults(None)
    assert defaults["oar_runtimes"][0] == {"id": "antigravity", "label": "Antigravity (agy)", "available": True}
    assert defaults["oar_runtime"] == "antigravity"


if __name__ == "__main__":
    unittest.main()
