import json
from pathlib import Path

from codoxear.session_launch_plan import LaunchPlanDeps, LaunchPlanRequest, prepare_launch_plan
from codoxear.session_resume import resume_candidate_from_log
from codoxear import util


def deps(tmp_path):
    return LaunchPlanDeps(resolve_dir_target=lambda cwd, **kw: Path(cwd), create_git_worktree=lambda cwd, branch: cwd,
        codex_trust_override_for_path=lambda cwd: "", list_resume_candidates_for_cwd=lambda *a, **kw: [],
        resume_candidate_from_log=lambda path, **kw: resume_candidate_from_log(path, read_session_meta=util.read_session_meta_payload, is_subagent_session_meta=lambda meta: False, **kw),
        live_session_for_resume_target=lambda *a: None, load_env_file=lambda p: {}, environ={},
        dotenv_path=tmp_path / "absent", homes={"oar": tmp_path / "app"}, python_executable="/python")


def test_oar_plan_uses_host_and_app_dir(tmp_path):
    plan = prepare_launch_plan(LaunchPlanRequest(cwd=str(tmp_path), agent_backend="oar", model="m", reasoning_effort="high"), deps=deps(tmp_path))
    assert plan.argv[:4] == ["/python", "-m", "codoxear.oar_host", "--session-id"]
    assert len(plan.argv[4]) == 32
    assert plan.argv[5:] == ["--runtime", "antigravity", "--cwd", str(tmp_path), "--app-dir", str(tmp_path / "app"), "--model", "m", "--effort", "high"]


def test_oar_resume_validates_and_uses_native_id(tmp_path):
    log = tmp_path / "session.jsonl"
    log.write_text(json.dumps({"type": "oar_session_open", "sessionId": "native-id", "cwd": str(tmp_path)}) + "\n")
    plan = prepare_launch_plan(LaunchPlanRequest(cwd=str(tmp_path), agent_backend="oar", resume_session_id="native-id", resume_row={"log_path": str(log)}), deps=deps(tmp_path))
    assert plan.argv[-4:] == ["--resume", "native-id", "--log-path", str(log)]


def test_oar_resume_only_reuses_an_existing_file(tmp_path, monkeypatch):
    from collections import UserDict
    from codoxear.agent_backend import get_agent_backend

    backend = get_agent_backend("oar")
    monkeypatch.setenv("HOME", str(tmp_path))
    log = tmp_path / "session.jsonl"
    log.touch()
    assert backend.build_resume_args(resume_id="native", resume_row=UserDict(log_path="~/session.jsonl")) == [
        "--resume", "native", "--log-path", str(log),
    ]
    for candidate in (None, [], {}, {"log_path": ""}, {"log_path": " "}, {"log_path": 123},
                      {"log_path": str(tmp_path)}, {"log_path": str(tmp_path / "missing.jsonl")}):
        assert backend.build_resume_args(resume_id="native", resume_row=candidate) == ["--resume", "native"]


def test_every_oar_runtime_is_accepted_by_request_and_launch(tmp_path):
    from codoxear.agent_backend.oar import OAR_SUPPORTED_RUNTIMES
    from codoxear.launch_config import parse_new_session_launch_request

    for runtime in OAR_SUPPORTED_RUNTIMES:
        request = parse_new_session_launch_request({"cwd": str(tmp_path), "agent_backend": "oar", "oar_runtime": runtime},
            default_agent_backend="pi", codex_launch_defaults_provider=lambda: {}, pi_launch_defaults_provider=lambda: {})
        assert request.oar_runtime == runtime
        plan = prepare_launch_plan(LaunchPlanRequest(cwd=str(tmp_path), agent_backend="oar", oar_runtime=runtime), deps=deps(tmp_path))
        assert plan.argv[plan.argv.index("--runtime") + 1] == runtime


def test_unknown_oar_runtime_is_rejected_at_both_boundaries(tmp_path):
    import pytest
    from codoxear.launch_config import parse_new_session_launch_request

    for runtime in ("unknown", "pi"):
        with pytest.raises(ValueError, match=f"unsupported OAR runtime: {runtime}"):
            parse_new_session_launch_request({"cwd": str(tmp_path), "agent_backend": "oar", "oar_runtime": runtime},
            default_agent_backend="pi", codex_launch_defaults_provider=lambda: {}, pi_launch_defaults_provider=lambda: {})
        with pytest.raises(ValueError, match=f"unsupported OAR runtime: {runtime}"):
            prepare_launch_plan(LaunchPlanRequest(cwd=str(tmp_path), agent_backend="oar", oar_runtime=runtime), deps=deps(tmp_path))
