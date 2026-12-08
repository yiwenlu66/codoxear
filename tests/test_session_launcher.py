from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from codoxear.launch_ledger import LaunchAttemptRecorder
from codoxear.session_launcher import LaunchContextRequest
from codoxear.session_launcher import LaunchProcessDeps
from codoxear.session_launcher import LaunchProcessFailure
from codoxear.session_launcher import LaunchProcessRequest
from codoxear.session_launcher import drain_stream
from codoxear.session_launcher import launch_broker_process
from codoxear.session_launcher import prepare_launch_process_context
from codoxear.session_launcher import wait_for_spawned_broker_meta
from codoxear.session_launcher import wait_or_raise


def _request(*, create_in_tmux: bool = False) -> LaunchProcessRequest:
    return LaunchProcessRequest(
        argv=[sys.executable, "-m", "codoxear.broker", "--cwd", "/tmp/work", "--", "--flag"],
        env={"CODEX_WEB_AGENT_BACKEND": "codex", "CODEX_HOME": "/tmp/codex-home"},
        agent_backend="codex",
        spawn_cwd=Path("/tmp/work"),
        launch_id="launch-test",
        spawn_nonce="nonce1234567890",
        create_in_tmux=create_in_tmux,
        tmux_session_name="codoxear-test",
        repo_root=Path("/repo"),
        model_provider="provider-a",
        preferred_auth_method="apikey",
        model="gpt-test",
        reasoning_effort="low",
        service_tier="fast",
    )


def _recorder(records: list[dict]) -> LaunchAttemptRecorder:
    counter = {"value": 10.0}

    def now() -> float:
        counter["value"] += 1.0
        return counter["value"]

    def persist(record: dict) -> dict:
        rec = dict(record)
        records.append(rec)
        return rec

    return LaunchAttemptRecorder({"launch_id": "launch-test", "created_ts": 1.0}, record_launch_attempt=persist, now=now)


def _deps(**overrides) -> LaunchProcessDeps:
    values = {
        "which_tmux": lambda name: {"tmux": "/usr/bin/tmux", "systemd-run": "/usr/bin/systemd-run"}.get(name),
        "run": lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout="%8\n", stderr=""),
        "popen": lambda *args, **kwargs: SimpleNamespace(pid=1234, stderr=None, wait=lambda: 0),
        "wait_or_raise": lambda *args, **kwargs: None,
        "wait_for_spawned_broker_meta": lambda _nonce: {"broker_pid": 5678},
        "tmux_pane_snapshot": lambda *args, **kwargs: {"tmux_pane_id": "%8", "tmux_pane_dead": "0", "tmux_window": "work-nonce"},
        "drain_stream": lambda _stream: None,
    }
    values.update(overrides)
    return LaunchProcessDeps(**values)


def test_prepare_launch_process_context_sets_env_record_and_request() -> None:
    records: list[dict] = []
    env = {"CODEX_WEB_AGENT_BACKEND": "codex"}
    token_calls: list[int] = []

    def token_hex(nbytes: int) -> str:
        token_calls.append(nbytes)
        return {4: "abcd1234", 8: "nonce9876543210"}[nbytes]

    context = prepare_launch_process_context(
        LaunchContextRequest(
            argv=["python", "-m", "codoxear.broker", "--cwd", "/tmp/work", "--"],
            env=env,
            agent_backend="codex",
            spawn_cwd=Path("/tmp/work"),
            requested_cwd="/tmp/requested",
            create_in_tmux=True,
            tmux_session_name="codoxear-test",
            repo_root=Path("/repo"),
            resume_session_id="resume-a",
            worktree_branch="feature/refactor",
            model_provider="provider-a",
            preferred_auth_method="apikey",
            model="gpt-test",
            reasoning_effort="low",
            service_tier="fast",
        ),
        record_launch_attempt=lambda record: records.append(dict(record)) or dict(record),
        now=lambda: 123.456,
        token_hex=token_hex,
        stderr=None,
    )

    assert token_calls == [4, 8]
    assert env["CODEX_WEB_LAUNCH_ID"] == "launch-123456-abcd1234"
    assert env["CODEX_WEB_SPAWN_NONCE"] == "nonce9876543210"
    assert context.request.argv == ["python", "-m", "codoxear.broker", "--cwd", "/tmp/work", "--"]
    assert context.request.env is env
    assert context.request.launch_id == "launch-123456-abcd1234"
    assert context.request.spawn_nonce == "nonce9876543210"
    assert context.request.create_in_tmux is True
    assert context.request.tmux_session_name == "codoxear-test"
    assert context.request.resume_session_id == "resume-a"
    assert context.request.model_provider == "provider-a"
    assert context.request.service_tier == "fast"

    persisted = context.recorder.record("starting", transport="tmux")
    assert persisted == {
        "launch_id": "launch-123456-abcd1234",
        "state": "starting",
        "agent_backend": "codex",
        "cwd": "/tmp/work",
        "requested_cwd": "/tmp/requested",
        "created_ts": 123.456,
        "updated_ts": 123.456,
        "spawn_nonce": "nonce9876543210",
        "model_provider": "provider-a",
        "preferred_auth_method": "apikey",
        "model": "gpt-test",
        "reasoning_effort": "low",
        "service_tier": "fast",
        "resume_session_id": "resume-a",
        "worktree_branch": "feature/refactor",
        "transport": "tmux",
    }
    assert records == [persisted]


def test_prepare_launch_process_context_uses_fresh_base_copy_for_records() -> None:
    persisted_records: list[dict] = []
    now_values = iter([1.25, 2.5, 3.75])

    def persist(record: dict) -> dict:
        persisted_records.append(record)
        return record

    context = prepare_launch_process_context(
        LaunchContextRequest(
            argv=["broker"],
            env={},
            agent_backend="pi",
            spawn_cwd=Path("/tmp/spawn"),
            requested_cwd="/tmp/requested",
            create_in_tmux=False,
            tmux_session_name="codoxear",
            repo_root=Path("/repo"),
        ),
        record_launch_attempt=persist,
        now=lambda: next(now_values),
        token_hex=lambda nbytes: "aaaa" if nbytes == 4 else "bbbbbbbb",
    )

    first = context.recorder.record("broker_spawned", transport="direct", broker_pid=123)
    first["agent_backend"] = "mutated-output-copy"
    second = context.recorder.record("broker_ready", transport="direct", broker_pid=123)
    assert persisted_records[0]["state"] == "broker_spawned"
    assert persisted_records[0]["agent_backend"] == "mutated-output-copy"
    assert persisted_records[0]["cwd"] == "/tmp/spawn"
    assert persisted_records[0]["requested_cwd"] == "/tmp/requested"
    assert persisted_records[0]["created_ts"] == 1.25
    assert persisted_records[0]["updated_ts"] == 2.5
    assert persisted_records[0]["launch_id"] == "launch-1250-aaaa"
    assert persisted_records[0]["spawn_nonce"] == "bbbbbbbb"
    assert persisted_records[0]["transport"] == "direct"
    assert persisted_records[0]["broker_pid"] == 123
    assert second["state"] == "broker_ready"
    assert second["agent_backend"] == "pi"
    assert second["created_ts"] == 1.25
    assert second["updated_ts"] == 3.75


def test_session_launcher_import_does_not_load_server() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import sys; import codoxear.session_launcher; raise SystemExit('codoxear.server' in sys.modules)"],
        check=False,
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_wait_or_raise_reports_early_exit_with_decoded_stderr() -> None:
    communicate_calls: list[float] = []

    class Proc:
        def poll(self) -> int:
            return 7

        def communicate(self, *, timeout: float):
            communicate_calls.append(timeout)
            return b"", "ignored text stderr"

    with pytest.raises(RuntimeError) as err:
        wait_or_raise(Proc(), label="broker", timeout_s=1.0, now=iter([0.0, 0.0]).__next__)

    assert str(err.value) == "broker exited early (rc=7): "
    assert communicate_calls == [0.5]


def test_wait_or_raise_decodes_byte_stderr_and_bounds_message() -> None:
    message = b"x" * 4100

    class Proc:
        def poll(self) -> int:
            return 2

        def communicate(self, *, timeout: float):
            return b"", message

    with pytest.raises(RuntimeError) as err:
        wait_or_raise(Proc(), label="agent", timeout_s=1.0, now=iter([0.0, 0.0]).__next__)

    assert str(err.value) == f"agent exited early (rc=2): {'x' * 4000}"


def test_wait_or_raise_sleeps_until_timeout_when_process_stays_running() -> None:
    sleeps: list[float] = []
    polls: list[str] = []

    class Proc:
        def poll(self):
            polls.append("poll")
            return None

    wait_or_raise(
        Proc(),
        label="broker",
        timeout_s=0.5,
        now=iter([0.0, 0.0, 0.5]).__next__,
        sleep=lambda seconds: sleeps.append(seconds),
    )

    assert polls == ["poll"]
    assert sleeps == [0.05]


def test_drain_stream_reads_until_eof_and_closes() -> None:
    reads: list[int] = []
    closed: list[bool] = []
    chunks = iter([b"abc", b"def", b""])

    class Stream:
        def read(self, size: int) -> bytes:
            reads.append(size)
            return next(chunks)

        def close(self) -> None:
            closed.append(True)

    drain_stream(Stream())

    assert reads == [65536, 65536, 65536]
    assert closed == [True]


def test_launch_broker_process_direct_records_spawn_and_starts_wait_thread() -> None:
    records: list[dict] = []
    popen_calls: list[tuple[tuple, dict]] = []
    thread_targets: list[object] = []

    class Proc:
        pid = 2468
        stderr = None

        def wait(self) -> int:
            return 0

    def popen(*args, **kwargs):
        popen_calls.append((args, kwargs))
        return Proc()

    with patch.object(threading.Thread, "start", lambda self: thread_targets.append(getattr(self, "_target", None))):
        result = launch_broker_process(_request(), recorder=_recorder(records), deps=_deps(popen=popen))

    assert result == {"broker_pid": 2468}
    assert [record["state"] for record in records] == ["starting", "broker_spawned"]
    assert records[0]["transport"] == "direct"
    assert records[1]["transport"] == "direct"
    assert records[1]["broker_pid"] == 2468
    assert popen_calls[0][0][0] == _request().argv
    assert popen_calls[0][1]["env"]["CODEX_WEB_AGENT_BACKEND"] == "codex"
    assert popen_calls[0][1]["start_new_session"] is True
    assert len(thread_targets) == 1


def test_launch_broker_process_direct_failure_raises_record() -> None:
    records: list[dict] = []

    class Proc:
        pid = 2469
        stderr = None

        def wait(self) -> int:
            return 0

    def wait_or_raise(*args, **kwargs) -> None:
        raise RuntimeError("broker exited early (rc=1): boom")

    with pytest.raises(LaunchProcessFailure) as err:
        launch_broker_process(
            _request(),
            recorder=_recorder(records),
            deps=_deps(popen=lambda *args, **kwargs: Proc(), wait_or_raise=wait_or_raise),
        )

    assert [record["state"] for record in records] == ["starting", "failed"]
    assert err.value.record["state"] == "failed"
    assert err.value.record["stage"] == "broker_early_exit"
    assert "boom" in err.value.record["error"]
    assert err.value.record["broker_pid"] == 2469
    assert err.value.record["transport"] == "direct"


def test_launch_broker_process_tmux_metadata_delay_returns_pending_and_records_context() -> None:
    records: list[dict] = []
    run_calls: list[tuple[tuple, dict]] = []
    request = _request(create_in_tmux=True)

    def run(*args, **kwargs):
        run_calls.append((args, kwargs))
        return subprocess.CompletedProcess(args[0], 0, stdout="%8\n", stderr="")

    def wait_meta(_nonce: str) -> dict:
        raise TimeoutError("metadata not ready")

    result = launch_broker_process(
        request,
        recorder=_recorder(records),
        deps=_deps(run=run, wait_for_spawned_broker_meta=wait_meta),
    )

    assert result["pending"] is True
    assert result["launch_id"] == "launch-test"
    assert result["tmux_session"] == "codoxear-test"
    assert result["tmux_window"].startswith("work-")
    assert request.env["CODEX_WEB_TRANSPORT"] == "tmux"
    assert request.env["CODEX_WEB_TMUX_SESSION"] == "codoxear-test"
    assert request.env["CODEX_WEB_TMUX_WINDOW"] == result["tmux_window"]
    assert [record["state"] for record in records] == ["starting", "tmux_pane_created", "tmux_pane_created"]
    assert records[-1]["stage"] == "broker_metadata_pending"
    assert records[-1]["error"] == "metadata not ready"
    tmux_argv = run_calls[0][0][0]
    assert tmux_argv[:8] == ["/usr/bin/tmux", "new-window", "-d", "-P", "-F", "#{pane_id}", "-t", "codoxear-test:"]
    shell_cmd = tmux_argv[-1]
    assert "CODEX_WEB_TRANSPORT=tmux" in shell_cmd
    assert "CODEX_WEB_LAUNCH_ID=launch-test" in shell_cmd
    assert "unset CODEX_HOME PI_HOME CLAUDE_CONFIG_DIR" in shell_cmd


def test_launch_broker_process_direct_spawn_failure_raises_record() -> None:
    records: list[dict] = []

    def popen(*args, **kwargs):
        raise OSError("no broker")

    with pytest.raises(LaunchProcessFailure) as err:
        launch_broker_process(_request(), recorder=_recorder(records), deps=_deps(popen=popen))

    assert [record["state"] for record in records] == ["starting", "failed"]
    assert err.value.record["stage"] == "broker_spawn"
    assert err.value.record["transport"] == "direct"
    assert err.value.record["error"] == "spawn failed: no broker"


def test_launch_broker_process_direct_stderr_starts_drain_before_wait_thread() -> None:
    records: list[dict] = []
    stderr_stream = object()
    thread_targets: list[object] = []
    thread_args: list[tuple] = []

    class Proc:
        pid = 2470

        def __init__(self) -> None:
            self.stderr = stderr_stream

        def wait(self) -> int:
            return 0

    def drain_stream(stream: object) -> None:
        assert stream is stderr_stream

    def start_thread(self) -> None:
        thread_targets.append(getattr(self, "_target", None))
        thread_args.append(getattr(self, "_args", ()))

    with patch.object(threading.Thread, "start", start_thread):
        result = launch_broker_process(
            _request(),
            recorder=_recorder(records),
            deps=_deps(popen=lambda *args, **kwargs: Proc(), drain_stream=drain_stream),
        )

    assert result == {"broker_pid": 2470}
    assert [record["state"] for record in records] == ["starting", "broker_spawned"]
    assert thread_targets[0] is drain_stream
    assert getattr(thread_targets[1], "__name__", "") == "wait"
    assert thread_args[0] == (stderr_stream,)
    assert thread_args[1] == ()


def test_launch_broker_process_tmux_success_records_broker_meta_bound() -> None:
    records: list[dict] = []
    result = launch_broker_process(_request(create_in_tmux=True), recorder=_recorder(records), deps=_deps())

    assert result == {"broker_pid": 5678, "tmux_session": "codoxear-test", "tmux_window": "work-nonce1"}
    assert [record["state"] for record in records] == ["starting", "tmux_pane_created", "broker_meta_bound"]
    assert records[1]["tmux_attempts"] == [{"cmd": "new-window", "returncode": 0, "stderr": "", "stdout": "%8"}]
    assert records[2]["transport"] == "tmux"
    assert records[2]["tmux_pane_id"] == "%8"
    assert records[2]["broker_pid"] == 5678


def test_launch_broker_process_tmux_missing_session_duplicate_retry_then_success() -> None:
    records: list[dict] = []
    run_results = iter(
        [
            subprocess.CompletedProcess(["tmux", "new-window"], 1, stdout="", stderr="can't find session: codoxear-test"),
            subprocess.CompletedProcess(["tmux", "new-session"], 1, stdout="", stderr="duplicate session: codoxear-test"),
            subprocess.CompletedProcess(["tmux", "new-window"], 0, stdout="%9\n", stderr=""),
        ]
    )
    run_cmds: list[str] = []

    def run(argv: list[str], **kwargs):
        # The server-creating invocation is wrapped in a transient scope, so the
        # tmux verb is no longer argv[1]; record the verb itself.
        run_cmds.append(next(name for name in ("new-window", "new-session") if name in argv))
        return next(run_results)

    result = launch_broker_process(_request(create_in_tmux=True), recorder=_recorder(records), deps=_deps(run=run))

    assert result["broker_pid"] == 5678
    assert run_cmds == ["new-window", "new-session", "new-window"]
    assert records[1]["tmux_attempts"] == [
        {"cmd": "new-window", "returncode": 1, "stderr": "can't find session: codoxear-test", "stdout": ""},
        {"cmd": "new-session", "returncode": 1, "stderr": "duplicate session: codoxear-test", "stdout": ""},
        {"cmd": "new-window-after-duplicate", "returncode": 0, "stderr": "", "stdout": "%9"},
    ]


def test_launch_broker_process_tmux_launch_failure_raises_record() -> None:
    records: list[dict] = []

    def run(argv: list[str], **kwargs):
        return subprocess.CompletedProcess(argv, 2, stdout="", stderr="tmux refused")

    with pytest.raises(LaunchProcessFailure) as err:
        launch_broker_process(_request(create_in_tmux=True), recorder=_recorder(records), deps=_deps(run=run))

    assert [record["state"] for record in records] == ["starting", "failed"]
    assert err.value.record["stage"] == "tmux_launch"
    assert err.value.record["transport"] == "tmux"
    assert err.value.record["tmux_exit_status"] == 2
    assert err.value.record["tmux_stderr"] == "tmux refused"
    assert err.value.record["tmux_attempts"] == [{"cmd": "new-window", "returncode": 2, "stderr": "tmux refused", "stdout": ""}]


def test_launch_broker_process_tmux_missing_broker_pid_raises_record() -> None:
    records: list[dict] = []

    with pytest.raises(LaunchProcessFailure) as err:
        launch_broker_process(
            _request(create_in_tmux=True),
            recorder=_recorder(records),
            deps=_deps(wait_for_spawned_broker_meta=lambda _nonce: {"broker_pid": "5678"}),
        )

    assert [record["state"] for record in records] == ["starting", "tmux_pane_created", "failed"]
    assert err.value.record["stage"] == "broker_metadata"
    assert err.value.record["transport"] == "tmux"
    assert err.value.record["metadata"] == {"broker_pid": "5678"}


def test_launch_broker_process_tmux_dead_pane_metadata_failure_raises_with_fresh_snapshot() -> None:
    records: list[dict] = []
    snapshots = iter(
        [
            {"tmux_pane_id": "%8", "tmux_pane_dead": "1", "tmux_window": "work-nonce"},
            {"tmux_pane_id": "%8", "tmux_pane_dead": "1", "tmux_pane_dead_status": "42", "tmux_window": "work-nonce"},
        ]
    )
    snapshot_calls: list[dict] = []

    def snapshot(*args, **kwargs):
        snapshot_calls.append(kwargs)
        return next(snapshots)

    with pytest.raises(LaunchProcessFailure) as err:
        launch_broker_process(
            _request(create_in_tmux=True),
            recorder=_recorder(records),
            deps=_deps(tmux_pane_snapshot=snapshot, wait_for_spawned_broker_meta=lambda _nonce: (_ for _ in ()).throw(TimeoutError("metadata not ready"))),
        )

    assert [record["state"] for record in records] == ["starting", "tmux_pane_created", "failed"]
    assert len(snapshot_calls) == 2
    assert err.value.record["stage"] == "broker_metadata"
    assert err.value.record["tmux_pane_dead_status"] == "42"
    assert err.value.record["error"] == "metadata not ready"


def test_wait_for_spawned_broker_meta_skips_invalid_metadata_until_live_match() -> None:
    with TemporaryDirectory() as td:
        sock_dir = Path(td)
        for name in ["a-bad-json", "b-other-nonce", "c-dead-pid", "d-good"]:
            (sock_dir / f"{name}.json").write_text("{}", encoding="utf-8")
        metas = {
            "b-other-nonce.json": {"spawn_nonce": "other", "broker_pid": 111},
            "c-dead-pid.json": {"spawn_nonce": "target", "broker_pid": 0},
            "d-good.json": {"spawn_nonce": "target", "broker_pid": 222},
        }
        read_paths: list[str] = []
        live_checks: list[tuple[int, str]] = []

        def read_metadata(path: Path, *, sock: Path) -> dict:
            read_paths.append(path.name)
            if path.name == "a-bad-json.json":
                raise ValueError("bad json")
            return dict(metas[path.name])

        def required_live_pid(meta: dict, key: str, *, sock: Path) -> int:
            pid = meta[key]
            live_checks.append((pid, sock.name))
            if pid <= 0:
                raise ValueError("dead pid")
            return int(pid)

        meta = wait_for_spawned_broker_meta(
            "target",
            sock_dir=sock_dir,
            timeout_s=0.0,
            now=lambda: 0.0,
            read_metadata=read_metadata,
            required_live_pid=required_live_pid,
            sleep=lambda _seconds: None,
        )

    assert meta == {"spawn_nonce": "target", "broker_pid": 222}
    assert read_paths == ["a-bad-json.json", "b-other-nonce.json", "c-dead-pid.json", "d-good.json"]
    assert live_checks == [(0, "c-dead-pid.sock"), (222, "d-good.sock")]


def test_wait_for_spawned_broker_meta_timeout_uses_bounded_poll_loop() -> None:
    now_values = iter([0.0, 0.0, 0.1])
    sleeps: list[float] = []
    with TemporaryDirectory() as td:
        with pytest.raises(RuntimeError, match="tmux launch did not publish broker metadata within 0.0s"):
            wait_for_spawned_broker_meta(
                "missing",
                sock_dir=Path(td),
                timeout_s=0.0,
                now=lambda: next(now_values),
                sleep=lambda seconds: sleeps.append(seconds),
            )

    assert sleeps == [0.05]


def test_tmux_server_is_created_in_a_transient_scope() -> None:
    """The tmux server must not be born inside this service's cgroup.

    Whichever unit starts the server owns it, and a stop (or a failure path) can
    sweep the unit's remaining processes; that took the tmux server down in
    production and every session in it with it — including sessions the user had
    opened from their own shell. Creating the server through a transient user
    scope puts it, and the panes it spawns, outside this unit.
    """
    records: list[dict] = []
    calls: list[list[str]] = []

    def run(argv, **kwargs):
        calls.append(list(argv))
        if "new-window" in argv:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="can't find session: codoxear-test")
        return subprocess.CompletedProcess(argv, 0, stdout="%8\n", stderr="")

    deps = _deps(run=run)
    result = launch_broker_process(_request(create_in_tmux=True), recorder=_recorder(records), deps=deps)

    assert result["broker_pid"] == 5678
    new_session = next(call for call in calls if "new-session" in call)
    assert new_session[0] == "/usr/bin/systemd-run"
    assert new_session[1:4] == ["--user", "--scope", "--collect"]
    assert new_session[4].startswith("--unit=codoxear-tmux-")
    assert new_session[5] == "/usr/bin/tmux"
    assert records[1]["tmux_attempts"][-1]["cmd"] == "new-session"


def test_tmux_launch_falls_back_when_systemd_run_is_unusable() -> None:
    """A host where systemd-run cannot start must still launch the session."""
    calls: list[list[str]] = []
    records: list[dict] = []

    def run(argv, **kwargs):
        calls.append(list(argv))
        if "new-window" in argv:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="can't find session: codoxear-test")
        if argv[0].endswith("systemd-run"):
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="Failed to connect to bus: No such file or directory")
        return subprocess.CompletedProcess(argv, 0, stdout="%8\n", stderr="")

    launch_broker_process(_request(create_in_tmux=True), recorder=_recorder(records), deps=_deps(run=run))
    commands = [attempt["cmd"] for attempt in records[1]["tmux_attempts"]]
    assert commands == ["new-window", "new-session", "new-session-bare"]
    bare = [call for call in calls if call[0] == "/usr/bin/tmux" and "new-session" in call]
    assert bare and bare[-1][0] == "/usr/bin/tmux"


def test_host_without_systemd_run_keeps_the_plain_tmux_invocation() -> None:
    calls: list[list[str]] = []

    def run(argv, **kwargs):
        calls.append(list(argv))
        if "new-window" in argv:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="can't find session: codoxear-test")
        return subprocess.CompletedProcess(argv, 0, stdout="%8\n", stderr="")

    deps = _deps(run=run, which_tmux=lambda name: "/usr/bin/tmux" if name == "tmux" else None)
    launch_broker_process(_request(create_in_tmux=True), recorder=_recorder([]), deps=deps)
    new_session = next(call for call in calls if "new-session" in call)
    assert new_session[:2] == ["/usr/bin/tmux", "new-session"]

def test_tmux_out_of_descriptors_raises_the_server_limit_and_retries_once() -> None:
    """A full tmux server is a limit problem: raise it, then launch normally.

    One descriptor per pane accumulates for the server's whole life, so a server
    inherited from a 1024-limited shell fails every new session at 1024 panes.
    Recovering must not require the reader to find the server pid by hand.
    """
    records: list[dict] = []
    state = {"raised": False, "launches": 0, "calls": []}
    limits_table = "RESOURCE DESCRIPTION                 SOFT   HARD\nNOFILE   max number of open files    1024 524288\n"

    def run(argv: list[str], **kwargs):
        state["calls"].append(list(argv))
        if "display-message" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout="1062373\n", stderr="")
        if argv[0].endswith("prlimit"):
            if argv[-1].startswith("--nofile="):
                state["raised"] = True
                return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
            assert argv[-1] == "--nofile", argv
            return subprocess.CompletedProcess(argv, 0, stdout=limits_table, stderr="")
        if "new-window" in argv or "new-session" in argv:
            state["launches"] += 1
            if not state["raised"]:
                return subprocess.CompletedProcess(argv, 1, stdout="", stderr="server exited unexpectedly: too many open files")
            return subprocess.CompletedProcess(argv, 0, stdout="%9\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    result = launch_broker_process(
        _request(create_in_tmux=True),
        recorder=_recorder(records),
        deps=_deps(run=run, which=lambda name: "/usr/bin/prlimit" if name == "prlimit" else None),
    )

    assert result["broker_pid"] == 5678
    attempts = records[1]["tmux_attempts"]
    raise_attempts = [item for item in attempts if item["cmd"] == "raise-nofile"]
    assert len(raise_attempts) == 1, attempts
    assert raise_attempts[0]["pid"] == "1062373"
    assert raise_attempts[0]["returncode"] == 0
    assert raise_attempts[0]["detail"] == "1024 -> 65536 of 524288"
    assert ["/usr/bin/prlimit", "--pid", "1062373", "--nofile=65536:524288"] in state["calls"]
    # The refused launch is retried after the limit moves, and the pane id that
    # the caller records comes from the retry.
    assert [item["cmd"] for item in attempts] == ["new-window", "raise-nofile", "new-window"]
    assert attempts[-1]["returncode"] == 0
    assert state["launches"] == 2


def test_tmux_out_of_descriptors_without_headroom_names_the_fix() -> None:
    records: list[dict] = []
    limits_table = "RESOURCE DESCRIPTION                 SOFT   HARD\nNOFILE   max number of open files    1024 1024\n"
    calls: list[list[str]] = []

    def run(argv: list[str], **kwargs):
        calls.append(list(argv))
        if "display-message" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout="42\n", stderr="")
        if argv[0].endswith("prlimit"):
            return subprocess.CompletedProcess(argv, 0, stdout=limits_table, stderr="")
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="server exited unexpectedly: too many open files")

    with pytest.raises(LaunchProcessFailure) as err:
        launch_broker_process(
            _request(create_in_tmux=True),
            recorder=_recorder(records),
            deps=_deps(run=run, which=lambda name: "/usr/bin/prlimit" if name == "prlimit" else None),
        )

    record = err.value.record
    assert record["stage"] == "tmux_launch"
    message = record["error"]
    assert "ran out of file descriptors" in message
    assert "prlimit --pid <tmux server pid> --nofile=65536" in message
    # A server with no headroom is never retried: nothing could change.
    assert [item["cmd"] for item in record["tmux_attempts"]] == ["new-window", "raise-nofile"]
    assert not any("--nofile=" in call[-1] for call in calls if call and call[0].endswith("prlimit"))


def test_tmux_launch_answers_the_click_as_soon_as_the_pane_exists() -> None:
    """The broker settle must not be part of the HTTP response.

    A tmux launch used to block the whole "New session" request on the broker
    writing its sidecar (~1.5 s). With an early window the response carries the
    launch id, and the real outcome is recorded by the background settle.
    """
    import threading

    records: list[dict] = []
    request = _request(create_in_tmux=True)
    early_calls: list[float | None] = []
    settled = threading.Event()

    def wait_meta(nonce: str, *, timeout_s: float | None = None) -> dict:
        early_calls.append(timeout_s)
        if timeout_s is not None:
            raise TimeoutError(f"tmux launch did not publish broker metadata within {timeout_s:.1f}s")
        settled.set()
        return {"broker_pid": 5678}

    result = launch_broker_process(
        request,
        recorder=_recorder(records),
        deps=_deps(wait_for_spawned_broker_meta=wait_meta, early_meta_wait_s=0.35),
    )

    assert result["pending"] is True
    assert result["launch_id"] == "launch-test"
    assert "broker_pid" not in result
    assert early_calls[0] == 0.35
    assert any(record.get("stage") == "broker_metadata_pending" for record in records)
    assert settled.wait(2.0), "the background settle never finished"
    assert any(record["state"] == "broker_meta_bound" and record.get("broker_pid") == 5678 for record in records)


def test_a_background_settle_that_fails_records_the_failure_for_the_provisional_row() -> None:
    import threading

    records: list[dict] = []
    request = _request(create_in_tmux=True)
    failed = threading.Event()
    calls: list[float | None] = []

    def wait_meta(nonce: str, *, timeout_s: float | None = None) -> dict:
        calls.append(timeout_s)
        if timeout_s is not None:
            raise TimeoutError("not yet")
        failed.set()
        raise TimeoutError("broker never published its sidecar")

    result = launch_broker_process(
        request,
        recorder=_recorder(records),
        deps=_deps(wait_for_spawned_broker_meta=wait_meta, early_meta_wait_s=0.35),
    )

    assert result["pending"] is True
    assert failed.wait(2.0), "the background settle never finished"
    assert records[-1]["state"] == "failed"
    assert records[-1]["stage"] == "broker_metadata"
    assert "broker never published its sidecar" in records[-1]["error"]
