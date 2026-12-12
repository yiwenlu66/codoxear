import unittest
from unittest.mock import patch

from codoxear.server import LaunchRequestValidationError
from codoxear.server import _parse_new_session_launch_request


class TestNewSessionLaunchRequest(unittest.TestCase):
    def test_parses_providerless_pi_with_null_legacy_fields(self) -> None:
        with patch("codoxear.server._read_pi_launch_defaults", return_value={"provider_choices": []}):
            req = _parse_new_session_launch_request({
                "agent_backend": "pi", "cwd": "/repo", "model": "default", "reasoning_effort": "high",
                "preferred_auth_method": None, "service_tier": None, "create_in_tmux": True,
                "resume_session_id": "  resume-me  ", "worktree_branch": "  feature/x  ", "args": ["--flag", ""],
            })
        self.assertEqual(req.agent_backend, "pi")
        self.assertIsNone(req.model_provider)
        self.assertIsNone(req.preferred_auth_method)
        self.assertIsNone(req.service_tier)
        self.assertIsNone(req.model)
        self.assertEqual(req.reasoning_effort, "high")
        self.assertTrue(req.create_in_tmux)
        self.assertEqual(req.resume_session_id, "resume-me")
        self.assertEqual(req.worktree_branch, "feature/x")
        self.assertEqual(req.args, ["--flag"])

    def test_pi_provider_is_passed_to_cli_when_defaults_are_incomplete(self) -> None:
        with patch("codoxear.server._read_pi_launch_defaults", return_value={"provider_choices": [], "reasoning_efforts_by_model": {}}):
            req = _parse_new_session_launch_request({"agent_backend": "pi", "cwd": "/repo", "model_provider": "anthropic", "model": "claude-haiku-4-5"})
        self.assertEqual(req.model_provider, "anthropic")
        self.assertEqual(req.model, "claude-haiku-4-5")

    def test_pi_provider_specific_request_ignores_stale_bare_model_reasoning(self) -> None:
        with patch(
            "codoxear.server._read_pi_launch_defaults",
            return_value={"provider_choices": ["occ"], "reasoning_efforts_by_model": {"claude-haiku-4-5": ["off"], "occ/claude-haiku-4-5": ["off"]}},
        ):
            req = _parse_new_session_launch_request({
                "agent_backend": "pi", "cwd": "/repo", "model_provider": "anthropic",
                "model": "claude-haiku-4-5", "reasoning_effort": "low",
            })
        self.assertEqual(req.model_provider, "anthropic")
        self.assertEqual(req.reasoning_effort, "low")

    def test_oar_literal_model_effort_and_runtime(self) -> None:
        req = _parse_new_session_launch_request({
            "agent_backend": "oar", "cwd": "/repo", "oar_runtime": "qwen", "model": "qwen3-coder",
            "reasoning_effort": "deep", "preferred_auth_method": None, "service_tier": None,
        })
        self.assertEqual(req.agent_backend, "oar")
        self.assertEqual(req.oar_runtime, "qwen")
        self.assertEqual(req.model, "qwen3-coder")
        self.assertEqual(req.reasoning_effort, "deep")
        self.assertIsNone(req.model_provider)

    def test_rejects_legacy_backends_and_unsupported_fields(self) -> None:
        for backend in ("codex", "cc"):
            with self.assertRaisesRegex(LaunchRequestValidationError, "agent_backend must be one of oar, pi"):
                _parse_new_session_launch_request({"agent_backend": backend, "cwd": "/repo"})
        with patch("codoxear.server._read_pi_launch_defaults", return_value={"provider_choices": []}):
            with self.assertRaisesRegex(LaunchRequestValidationError, "service_tier is not supported for pi"):
                _parse_new_session_launch_request({"agent_backend": "pi", "cwd": "/repo", "service_tier": "fast"})
        with self.assertRaisesRegex(LaunchRequestValidationError, "model_provider is not supported for oar"):
            _parse_new_session_launch_request({"agent_backend": "oar", "cwd": "/repo", "model_provider": "openai"})

    def test_cwd_error_preserves_field_marker(self) -> None:
        with self.assertRaises(LaunchRequestValidationError) as ctx:
            _parse_new_session_launch_request({"agent_backend": "pi", "cwd": ""})
        self.assertEqual(str(ctx.exception), "cwd required")
        self.assertEqual(ctx.exception.field, "cwd")

    def test_parser_uses_safe_defaults_when_pi_config_is_malformed(self) -> None:
        with patch("codoxear.server._read_pi_launch_defaults", side_effect=RuntimeError("bad pi config")):
            req = _parse_new_session_launch_request({"agent_backend": "pi", "cwd": "/repo", "model_provider": "macaron"})
        self.assertEqual(req.model_provider, "macaron")
        self.assertIsNone(req.preferred_auth_method)

    def test_pi_parser_safe_defaults_cover_reasoning_effort(self) -> None:
        with patch("codoxear.server._read_pi_launch_defaults", side_effect=RuntimeError("bad pi config")):
            with patch("codoxear.server._read_pi_reasoning_efforts_by_model", side_effect=AssertionError("must not reread malformed Pi models")):
                req = _parse_new_session_launch_request({"agent_backend": "pi", "cwd": "/repo", "reasoning_effort": "high"})
        self.assertEqual(req.reasoning_effort, "high")


if __name__ == "__main__":
    unittest.main()
