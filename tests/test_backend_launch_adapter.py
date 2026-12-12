import unittest
from pathlib import Path

from codoxear.agent_backend import OarBackend, PiBackend, get_agent_backend
from codoxear.backend_launch import apply_backend_environment
from codoxear.backend_launch import build_backend_args
from codoxear.backend_launch import build_backend_resume_args
from codoxear.backend_launch import build_tmux_inline_env
from codoxear.backend_launch import tmux_unset_vars
from codoxear.launch_config import LaunchRequestValidationError
from codoxear.launch_config import normalize_requested_model_provider
from codoxear.launch_config import normalize_requested_pi_reasoning_effort


class TestBackendLaunchAdapter(unittest.TestCase):
    def test_registry_returns_only_pi_and_oar_adapters(self) -> None:
        self.assertIsInstance(get_agent_backend("pi"), PiBackend)
        self.assertIsInstance(get_agent_backend("oar"), OarBackend)
        self.assertEqual(
            get_agent_backend("pi").build_resume_args(resume_id="sid", resume_row={"log_path": "/tmp/pi.jsonl"}),
            ["--session", "/tmp/pi.jsonl"],
        )
        self.assertEqual(get_agent_backend("oar").build_resume_args(resume_id="native"), ["--resume", "native"])

    def test_adapters_normalize_launch_request_options(self) -> None:
        kwargs = {
            "validation_error_type": LaunchRequestValidationError,
            "normalize_model_provider": normalize_requested_model_provider,
            "normalize_pi_reasoning_effort": normalize_requested_pi_reasoning_effort,
            "pi_launch_defaults_provider": lambda: {"reasoning_efforts_by_model": {"macaron/gpt-pi": ["off", "high"]}},
        }
        pi = get_agent_backend("pi").normalize_launch_request_options(
            {"model_provider": "macaron", "reasoning_effort": "high", "preferred_auth_method": None, "service_tier": None},
            model="gpt-pi",
            **kwargs,
        )
        self.assertEqual(pi, {"model_provider": "macaron", "preferred_auth_method": None, "reasoning_effort": "high", "service_tier": None})
        oar = get_agent_backend("oar").normalize_launch_request_options(
            {"reasoning_effort": "deep", "model_provider": None, "preferred_auth_method": None, "service_tier": None},
            model="gpt-oar",
            **kwargs,
        )
        self.assertEqual(oar, {"model_provider": None, "preferred_auth_method": None, "reasoning_effort": "deep", "service_tier": None})
        with self.assertRaises(LaunchRequestValidationError):
            get_agent_backend("oar").normalize_launch_request_options({"model_provider": "openai"}, model="gpt-oar", **kwargs)

    def test_adapters_project_launch_default_metadata(self) -> None:
        pi = get_agent_backend("pi").project_launch_defaults(
            {"provider_choices": ["macaron"], "reasoning_efforts": ["off", "high"]},
            reasoning_efforts=("off", "minimal", "high"),
        )
        self.assertEqual(pi["agent_backend"], "pi")
        self.assertEqual(pi["provider_choices"], ["macaron"])
        self.assertEqual(pi["reasoning_efforts"], ["off", "high"])
        self.assertFalse(pi["supports_fast"])
        oar = get_agent_backend("oar").project_launch_defaults({}, reasoning_efforts=())
        self.assertEqual(oar["agent_backend"], "oar")
        self.assertEqual(oar["provider_choices"], [])
        self.assertFalse(oar["supports_fast"])

    def test_backend_specific_args_and_resume_args(self) -> None:
        self.assertEqual(
            build_backend_args(agent_backend="pi", spawn_cwd=Path("/repo"), model_provider="macaron", model="gpt-5.4", reasoning_effort="medium"),
            ["--provider", "macaron", "--model", "gpt-5.4", "--thinking", "medium"],
        )
        self.assertEqual(
            build_backend_args(agent_backend="oar", spawn_cwd=Path("/repo"), model="gpt-oar", reasoning_effort="deep"),
            ["--model", "gpt-oar", "--effort", "deep"],
        )
        self.assertEqual(
            build_backend_resume_args(agent_backend="pi", resume_id="resume-a", resume_row={"log_path": "/tmp/pi.jsonl"}),
            ["--session", "/tmp/pi.jsonl"],
        )
        self.assertEqual(build_backend_resume_args(agent_backend="oar", resume_id="resume-a"), ["--resume", "resume-a"])

    def test_pi_sessiond_launch_args(self) -> None:
        args = get_agent_backend("pi").build_sessiond_launch_args(
            root_repo_dir=Path("/root-repo"),
            requested_cwd="/work",
            extra_args=["--debug"],
            model_provider="macaron",
            model="gpt-pi",
            reasoning_effort="high",
        )
        self.assertEqual(args, ["--provider", "macaron", "--model", "gpt-pi", "--thinking", "high", "--debug"])
        self.assertEqual(get_agent_backend("pi").sessiond_working_dir(root_repo_dir=Path("/root-repo"), requested_cwd="/work"), Path("/work"))

    def test_backend_environment_owns_home_and_request_vars(self) -> None:
        env = {
            "CODEX_HOME": "/old-codex",
            "PI_HOME": "/old-pi",
            "CLAUDE_CONFIG_DIR": "/old-claude",
            "CODEX_WEB_MODEL": "stale",
            "CODEX_WEB_TRANSPORT": "tmux",
        }
        apply_backend_environment(
            env,
            agent_backend="pi",
            homes={"pi": "/pi", "oar": "/app"},
            model_provider="macaron",
            model="gpt-5.4",
            reasoning_effort="high",
            resume_session_id="resume-a",
        )
        self.assertEqual(env["CODEX_WEB_OWNER"], "web")
        self.assertEqual(env["CODEX_WEB_AGENT_BACKEND"], "pi")
        self.assertEqual(env["PI_HOME"], "/old-pi")
        self.assertNotIn("CODEX_WEB_TRANSPORT", env)
        self.assertEqual(env["CODEX_WEB_MODEL_PROVIDER"], "macaron")
        self.assertEqual(env["CODEX_WEB_MODEL"], "gpt-5.4")
        self.assertEqual(env["CODEX_WEB_REASONING_EFFORT"], "high")
        self.assertEqual(env["CODEX_WEB_RESUME_SESSION_ID"], "resume-a")

    def test_tmux_inline_env_uses_pi_home_and_unset_contract(self) -> None:
        inline = build_tmux_inline_env(
            {"PI_HOME": "/pi"},
            agent_backend="pi",
            tmux_session="codoxear",
            tmux_window="work-abc123",
            launch_id="launch-1",
            spawn_nonce="nonce",
            model="gpt-pi",
            inherited_backend_bin="/bin/pi",
        )
        self.assertEqual(inline["CODEX_WEB_AGENT_BACKEND"], "pi")
        self.assertEqual(inline["CODEX_WEB_TRANSPORT"], "tmux")
        self.assertEqual(inline["PI_HOME"], "/pi")
        self.assertEqual(inline["CODEX_WEB_MODEL"], "gpt-pi")
        self.assertEqual(inline["PI_BIN"], "/bin/pi")
        unset = tmux_unset_vars()
        self.assertIn("CODEX_WEB_RESUME_LOG_PATH", unset)
        self.assertLess(unset.index("PI_HOME"), unset.index("CODEX_WEB_OWNER"))


if __name__ == "__main__":
    unittest.main()
