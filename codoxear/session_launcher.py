from __future__ import annotations

import os
import secrets
import shlex
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, NoReturn

from .agent_backend import get_agent_backend
from .backend_launch import build_tmux_inline_env
from .backend_launch import tmux_unset_vars
from .file_upload import safe_filename
from .launch_ledger import LaunchAttemptRecorder
from .sidecar_metadata import read_metadata as _read_sidecar_metadata
from .sidecar_metadata import required_live_pid as _metadata_required_live_pid


@dataclass(frozen=True)
class LaunchProcessRequest:
    argv: list[str]
    env: dict[str, str]
    agent_backend: str
    spawn_cwd: Path
    launch_id: str
    spawn_nonce: str
    create_in_tmux: bool
    tmux_session_name: str
    repo_root: Path
    resume_session_id: str | None = None
    model_provider: str | None = None
    preferred_auth_method: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    service_tier: str | None = None


@dataclass(frozen=True)
class LaunchProcessDeps:
    which_tmux: Callable[[str], str | None]
    run: Callable[..., subprocess.CompletedProcess[str]]
    popen: Callable[..., Any]
    wait_or_raise: Callable[..., None]
    wait_for_spawned_broker_meta: Callable[..., dict[str, Any]]
    tmux_pane_snapshot: Callable[..., dict[str, Any]]
    drain_stream: Callable[[Any], None]
    # How long the HTTP response waits for the broker's sidecar before handing
    # the rest of the settle to a background thread. ``None`` keeps the
    # historical blocking behavior (the default for direct launches and tests).
    early_meta_wait_s: float | None = None
    # The descriptor remedy shells out to `prlimit`; resolving it through the
    # same injected surface keeps every subprocess in tests on one seam.
    which: Callable[[str], str | None] = shutil.which


@dataclass(frozen=True)
class LaunchContextRequest:
    argv: list[str]
    env: dict[str, str]
    agent_backend: str
    spawn_cwd: Path
    requested_cwd: str
    create_in_tmux: bool
    tmux_session_name: str
    repo_root: Path
    resume_session_id: str | None = None
    worktree_branch: str | None = None
    model_provider: str | None = None
    preferred_auth_method: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    service_tier: str | None = None


@dataclass(frozen=True)
class LaunchProcessContext:
    request: LaunchProcessRequest
    recorder: LaunchAttemptRecorder


class LaunchProcessFailure(RuntimeError):
    def __init__(self, record: dict[str, Any]):
        super().__init__(str(record.get("error") or record.get("stage") or "session launch failed"))
        self.record = record


def _clean_optional_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    out = value.strip()
    return out or None


def prepare_launch_process_context(
    context: LaunchContextRequest,
    *,
    record_launch_attempt: Callable[[dict[str, Any]], dict[str, Any]],
    now: Callable[[], float] | None = None,
    token_hex: Callable[[int], str] | None = None,
    stderr: Any | None = None,
) -> LaunchProcessContext:
    now_fn = now or time.time
    token_fn = token_hex or secrets.token_hex
    launch_started_ts = now_fn()
    launch_id = f"launch-{int(launch_started_ts * 1000)}-{token_fn(4)}"
    spawn_nonce = token_fn(8)
    context.env["CODEX_WEB_LAUNCH_ID"] = launch_id
    context.env["CODEX_WEB_SPAWN_NONCE"] = spawn_nonce
    base_launch_record: dict[str, Any] = {
        "launch_id": launch_id,
        "state": "starting",
        "agent_backend": context.agent_backend,
        "cwd": str(context.spawn_cwd),
        "requested_cwd": context.requested_cwd,
        "created_ts": launch_started_ts,
        "updated_ts": launch_started_ts,
        "spawn_nonce": spawn_nonce,
        "model_provider": context.model_provider,
        "preferred_auth_method": context.preferred_auth_method,
        "model": context.model,
        "reasoning_effort": context.reasoning_effort,
        "service_tier": context.service_tier,
        "resume_session_id": context.resume_session_id,
        "worktree_branch": context.worktree_branch,
    }
    recorder = LaunchAttemptRecorder(
        base_launch_record,
        record_launch_attempt=record_launch_attempt,
        now=now_fn,
        stderr=stderr,
    )
    request = LaunchProcessRequest(
        argv=context.argv,
        env=context.env,
        agent_backend=context.agent_backend,
        spawn_cwd=context.spawn_cwd,
        launch_id=launch_id,
        spawn_nonce=spawn_nonce,
        create_in_tmux=context.create_in_tmux,
        tmux_session_name=context.tmux_session_name,
        repo_root=context.repo_root,
        resume_session_id=context.resume_session_id,
        model_provider=context.model_provider,
        preferred_auth_method=context.preferred_auth_method,
        model=context.model,
        reasoning_effort=context.reasoning_effort,
        service_tier=context.service_tier,
    )
    return LaunchProcessContext(request=request, recorder=recorder)


def wait_or_raise(
    proc: Any,
    *,
    label: str,
    timeout_s: float = 1.5,
    now: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> None:
    now_fn = now or time.time
    sleep_fn = sleep or time.sleep
    deadline = now_fn() + float(timeout_s)
    while now_fn() < deadline:
        rc = proc.poll()
        if rc is None:
            sleep_fn(0.05)
            continue
        _out, err = proc.communicate(timeout=0.5)
        err2 = err if isinstance(err, (bytes, bytearray)) else b""
        msg = bytes(err2).decode("utf-8", errors="replace").strip()
        msg = msg[-4000:] if msg else ""
        raise RuntimeError(f"{label} exited early (rc={rc}): {msg}")


def drain_stream(stream: Any) -> None:
    while True:
        chunk = stream.read(65536)
        if not chunk:
            break
    stream.close()


def wait_for_spawned_broker_meta(
    spawn_nonce: str,
    *,
    sock_dir: Path,
    timeout_s: float,
    now: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
    read_metadata: Callable[..., dict[str, Any]] = _read_sidecar_metadata,
    required_live_pid: Callable[..., int] = _metadata_required_live_pid,
) -> dict[str, Any]:
    now_fn = now or time.time
    sleep_fn = sleep or time.sleep
    deadline = now_fn() + max(timeout_s, 0.0)
    while now_fn() <= deadline:
        for meta_path in sorted(sock_dir.glob("*.json")):
            sock = meta_path.with_suffix(".sock")
            try:
                meta = read_metadata(meta_path, sock=sock)
            except ValueError:
                continue
            if _clean_optional_text(meta.get("spawn_nonce")) != spawn_nonce:
                continue
            try:
                required_live_pid(meta, "broker_pid", sock=sock)
            except ValueError:
                continue
            return meta
        sleep_fn(0.05)
    raise RuntimeError(f"tmux launch did not publish broker metadata within {timeout_s:.1f}s")


def _tmux_detail(proc: subprocess.CompletedProcess[str]) -> str:
    return (proc.stderr or proc.stdout or f"exit status {proc.returncode}").strip()


def _tmux_missing_session(detail: str) -> bool:
    low = detail.lower()
    return "can't find session" in low or "no server running" in low or "error connecting to" in low


def _tmux_duplicate_session(detail: str) -> bool:
    return "duplicate session" in detail.lower()


def _tmux_out_of_descriptors(detail: str) -> bool:
    """A server that ran out of file descriptors cannot open a new pane's pty.

    One descriptor per pane accumulates for the life of the server, so a tmux
    server started by a process with the old 1024 soft limit fails every new
    session once it fills, with only "too many open files" to explain it.
    """
    low = detail.lower()
    return "too many open files" in low


# The ceiling worth taking: enough headroom that a server never fills again,
# small enough to stay far below the kernel's per-user file-max.
_TMUX_NOFILE_TARGET = 65536


def _parse_prlimit_nofile(text: str) -> tuple[int, int] | None:
    """Read the (soft, hard) limits out of `prlimit --nofile` output."""
    for line in (text or "").splitlines():
        fields = line.split()
        if not fields or fields[0] != "NOFILE":
            continue
        numbers = [int(value) for value in fields if value.isdigit()]
        if len(numbers) >= 2:
            return numbers[-2], numbers[-1]
    return None


def _raise_tmux_server_nofile(
    tmux_bin: str,
    *,
    run: Callable[[list[str]], subprocess.CompletedProcess[str]],
    env: dict[str, str],
    attempts: list[dict[str, Any]],
    which: Callable[[str], str | None] = shutil.which,
) -> bool:
    """Raise the running tmux server's descriptor limit, leaving the hard cap.

    A server inherited its limit from whichever process created it, and tmux
    cannot raise its own; the soft limit can be raised up to the hard cap
    without privilege, which is exactly what a full server needs. Returns True
    when the limit moved, so the caller can retry the launch it just lost.
    """
    prlimit_bin = which("prlimit")
    if prlimit_bin is None:
        attempts.append({"cmd": "raise-nofile", "ok": False, "detail": "prlimit is not installed"})
        return False
    pid_proc = run([tmux_bin, "display-message", "-p", "#{pid}"])
    pid = (pid_proc.stdout or "").strip()
    if not pid.isdigit():
        attempts.append({"cmd": "raise-nofile", "ok": False, "detail": "no tmux server pid"})
        return False
    limits = _parse_prlimit_nofile(run([prlimit_bin, "--pid", pid, "--nofile"]).stdout or "")
    if limits is None:
        attempts.append({"cmd": "raise-nofile", "pid": pid, "ok": False, "detail": "unreadable descriptor limits"})
        return False
    soft, hard = limits
    target = min(hard, _TMUX_NOFILE_TARGET)
    if target <= soft:
        attempts.append({"cmd": "raise-nofile", "pid": pid, "ok": False, "detail": f"server already at {soft} of a {hard} hard cap"})
        return False
    raised = run([prlimit_bin, "--pid", pid, f"--nofile={target}:{hard}"])
    attempts.append(
        {
            "cmd": "raise-nofile",
            "pid": pid,
            "returncode": raised.returncode,
            "detail": f"{soft} -> {target} of {hard}",
            "stderr": (raised.stderr or "").strip(),
        }
    )
    return raised.returncode == 0


def _tmux_launch_fields(snapshot: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
    out = dict(snapshot or {})
    out.update(fields)
    return out


def launch_broker_process(
    request: LaunchProcessRequest,
    *,
    recorder: LaunchAttemptRecorder,
    deps: LaunchProcessDeps,
) -> dict[str, Any]:
    recorder.record("starting", transport="tmux" if request.create_in_tmux else "direct")

    def fail_launch(stage: str, error: BaseException | str, **extra: Any) -> NoReturn:
        raise LaunchProcessFailure(recorder.failure_record(stage, error, **extra))

    if request.create_in_tmux:
        return _launch_tmux_broker(request, recorder=recorder, deps=deps, fail_launch=fail_launch)
    return _launch_direct_broker(request, recorder=recorder, deps=deps, fail_launch=fail_launch)


def _tmux_scope_argv(tmux_argv: list[str], *, systemd_run_bin: str | None, scope_name: str) -> list[str]:
    """Run a tmux *server-creating* invocation outside this process's cgroup.

    The tmux server is a long-lived daemon: whichever unit starts it inherits
    ownership of it, and this service is restarted routinely. A unit stop can
    sweep the remaining processes in its cgroup, which is what took down the tmux
    server — and with it every session in it, including sessions the user had
    created from their own shell. Starting the server through a transient user
    scope keeps the server, and the panes it creates, out of this unit entirely.
    A host without systemd-run keeps the plain invocation.
    """
    if not systemd_run_bin:
        return list(tmux_argv)
    return [systemd_run_bin, "--user", "--scope", "--collect", f"--unit={scope_name}", *tmux_argv]


# A tmux error ("duplicate session", "can't find session") belongs to the retry
# chain below; only these markers mean systemd-run itself could not run, which is
# the one case where the bare invocation must be tried.
_SYSTEMD_RUN_FAILURE_MARKERS = ("bus", "systemd", "transient scope")


def _resolve_systemd_run(resolve: Callable[[str], str | None]) -> str | None:
    """Resolve systemd-run, refusing a path that is not systemd-run.

    The resolver handed to the launcher answers for any program name, so a host
    (or a test double) that maps everything to one binary must not produce a
    nonsense command line like `tmux --user --scope ...`.
    """
    candidate = resolve("systemd-run")
    if not candidate:
        return None
    return candidate if str(candidate).rsplit("/", 1)[-1].startswith("systemd-run") else None


def _systemd_run_unusable(detail: str) -> bool:
    text = str(detail or "").lower()
    return any(marker in text for marker in _SYSTEMD_RUN_FAILURE_MARKERS)


def _launch_tmux_broker(
    request: LaunchProcessRequest,
    *,
    recorder: LaunchAttemptRecorder,
    deps: LaunchProcessDeps,
    fail_launch: Callable[..., NoReturn],
) -> dict[str, Any]:
    tmux_bin = deps.which_tmux("tmux")
    if tmux_bin is None:
        raise ValueError("tmux is unavailable on this host")

    tmux_window = safe_filename(f"{request.spawn_cwd.name or 'session'}-{request.spawn_nonce[:6]}", default="session")
    request.env["CODEX_WEB_TRANSPORT"] = "tmux"
    request.env["CODEX_WEB_TMUX_SESSION"] = request.tmux_session_name
    request.env["CODEX_WEB_TMUX_WINDOW"] = tmux_window
    backend_bin_env_var = get_agent_backend(request.agent_backend).bin_env_var
    inline_env = build_tmux_inline_env(
        request.env,
        agent_backend=request.agent_backend,
        tmux_session=request.tmux_session_name,
        tmux_window=tmux_window,
        launch_id=request.launch_id,
        spawn_nonce=request.spawn_nonce,
        resume_session_id=request.resume_session_id,
        model_provider=request.model_provider,
        preferred_auth_method=request.preferred_auth_method,
        model=request.model,
        reasoning_effort=request.reasoning_effort,
        service_tier=request.service_tier,
        inherited_backend_bin=_clean_optional_text(os.environ.get(backend_bin_env_var)),
    )
    inline_argv = ["env", *[f"{key}={value}" for key, value in inline_env.items()], *request.argv]
    shell_cmd = f"cd {shlex.quote(str(request.repo_root))} && unset {shlex.join(tmux_unset_vars())} && exec {shlex.join(inline_argv)}"
    new_window_argv = [
        tmux_bin,
        "new-window",
        "-d",
        "-P",
        "-F",
        "#{pane_id}",
        "-t",
        f"{request.tmux_session_name}:",
        "-n",
        tmux_window,
        shell_cmd,
    ]
    systemd_run_bin = _resolve_systemd_run(deps.which_tmux)
    new_session_argv = _tmux_scope_argv(
        [
            tmux_bin,
            "new-session",
        "-d",
        "-P",
        "-F",
        "#{pane_id}",
        "-s",
        request.tmux_session_name,
            "-n",
            tmux_window,
            shell_cmd,
        ],
        systemd_run_bin=systemd_run_bin,
        scope_name=f"codoxear-tmux-{uuid.uuid4().hex[:12]}",
    )
    plain_new_session_argv = _tmux_scope_argv(
        [tmux_bin, "new-session", "-d", "-P", "-F", "#{pane_id}", "-s", request.tmux_session_name, "-n", tmux_window, shell_cmd],
        systemd_run_bin=None,
        scope_name="",
    )

    def tmux_run(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return deps.run(argv, capture_output=True, text=True, env=request.env, check=False)

    attempts: list[dict[str, Any]] = []

    def record_attempt(name: str, proc: subprocess.CompletedProcess[str]) -> subprocess.CompletedProcess[str]:
        attempts.append({"cmd": name, "returncode": proc.returncode, "stderr": (proc.stderr or "").strip(), "stdout": (proc.stdout or "").strip()})
        return proc

    def attempt_launch() -> subprocess.CompletedProcess[str]:
        proc = record_attempt("new-window", tmux_run(new_window_argv))
        if proc.returncode != 0 and _tmux_missing_session(_tmux_detail(proc)):
            proc = record_attempt("new-session", tmux_run(new_session_argv))
            if systemd_run_bin and proc.returncode != 0 and not (proc.stdout or "").strip() and _systemd_run_unusable(_tmux_detail(proc)):
                # systemd-run itself can be unusable (no user manager, no bus). The
                # session still has to start, so retry the bare invocation once.
                proc = record_attempt("new-session-bare", tmux_run(plain_new_session_argv))
            if proc.returncode != 0 and _tmux_duplicate_session(_tmux_detail(proc)):
                proc = record_attempt("new-window-after-duplicate", tmux_run(new_window_argv))
        return proc

    tmux_proc = attempt_launch()
    if tmux_proc.returncode != 0 and _tmux_out_of_descriptors(_tmux_detail(tmux_proc)):
        # A full server is a limit problem, not a launch problem: raise the
        # server's ceiling and give the same chain one more chance. The retry is
        # worth it because nothing about the request was wrong.
        if _raise_tmux_server_nofile(tmux_bin, run=tmux_run, env=request.env, attempts=attempts, which=deps.which):
            tmux_proc = attempt_launch()

    tmux_pane_id = _clean_optional_text(tmux_proc.stdout)
    if tmux_proc.returncode != 0:
        detail = _tmux_detail(tmux_proc)
        if _tmux_out_of_descriptors(detail):
            detail = (
                f"{detail} — the tmux server ran out of file descriptors (it spends one per pane) and its "
                f"limit could not be raised automatically; raise it with `prlimit --pid <tmux server pid> "
                f"--nofile={_TMUX_NOFILE_TARGET}`, or restart the server after raising your shell's `ulimit -n`"
            )
        fail_launch(
            "tmux_launch",
            f"tmux launch failed: {detail}",
            transport="tmux",
            tmux_session=request.tmux_session_name,
            tmux_window=tmux_window,
            spawn_nonce=request.spawn_nonce,
            tmux_exit_status=tmux_proc.returncode,
            tmux_stdout=(tmux_proc.stdout or "").strip(),
            tmux_stderr=(tmux_proc.stderr or "").strip(),
            tmux_attempts=attempts,
        )

    snapshot = deps.tmux_pane_snapshot(tmux_bin, pane_id=tmux_pane_id, window=tmux_window)
    recorder.record(
        "tmux_pane_created",
        **_tmux_launch_fields(
            snapshot,
            transport="tmux",
            tmux_session=request.tmux_session_name,
            tmux_window=tmux_window,
            tmux_attempts=attempts,
        ),
    )
    def pane_holds_a_live_broker_host() -> bool:
        return tmux_pane_id is not None and not snapshot.get("tmux_inspect_error") and str(snapshot.get("tmux_pane_dead") or "0") != "1"

    def record_meta_bound(meta: dict[str, Any]) -> int | None:
        broker_pid = meta.get("broker_pid")
        if not isinstance(broker_pid, int):
            return None
        recorder.record(
            "broker_meta_bound",
            transport="tmux",
            tmux_session=request.tmux_session_name,
            tmux_window=tmux_window,
            tmux_pane_id=tmux_pane_id,
            broker_pid=int(broker_pid),
        )
        return int(broker_pid)

    def complete_launch_in_background() -> None:
        """Settle the launch after the response has already gone out.

        The launch record then carries the real outcome (a failure row the
        user can see, or ``broker_meta_bound`` so a later restart does not
        resurrect the provisional row), and the client's own poll finds the
        live session. Nothing here may raise into the server's threads.
        """
        try:
            meta = deps.wait_for_spawned_broker_meta(request.spawn_nonce)
        except Exception as e:  # noqa: BLE001 - a background settle never propagates
            try:
                recorder.failure_record(
                    "broker_metadata",
                    e,
                    **_tmux_launch_fields(
                        deps.tmux_pane_snapshot(tmux_bin, pane_id=tmux_pane_id, window=tmux_window),
                        transport="tmux",
                        tmux_session=request.tmux_session_name,
                        tmux_window=tmux_window,
                        tmux_pane_id=tmux_pane_id,
                        spawn_nonce=request.spawn_nonce,
                    ),
                )
            except Exception:
                pass
            return
        try:
            if record_meta_bound(meta) is None:
                recorder.failure_record(
                    "broker_metadata",
                    "tmux launch metadata is missing broker_pid",
                    transport="tmux",
                    tmux_session=request.tmux_session_name,
                    tmux_window=tmux_window,
                    tmux_pane_id=tmux_pane_id,
                    spawn_nonce=request.spawn_nonce,
                    metadata=meta,
                )
        except Exception:
            pass

    try:
        # A tmux launch answers the click as soon as the pane exists: the
        # broker still has to boot and write its sidecar, and making the HTTP
        # response wait for that put ~1.5 s of dead time in front of every
        # "New session". A pane that has not produced its sidecar yet is not a
        # failure, so the provisional launch row stands and the wait finishes
        # off the request path.
        if deps.early_meta_wait_s is None:
            meta = deps.wait_for_spawned_broker_meta(request.spawn_nonce)
        else:
            meta = deps.wait_for_spawned_broker_meta(request.spawn_nonce, timeout_s=deps.early_meta_wait_s)
    except Exception as e:
        if pane_holds_a_live_broker_host():
            recorder.record(
                "tmux_pane_created",
                **_tmux_launch_fields(
                    snapshot,
                    stage="broker_metadata_pending",
                    error=str(e),
                    transport="tmux",
                    tmux_session=request.tmux_session_name,
                    tmux_window=tmux_window,
                ),
            )
            if deps.early_meta_wait_s is not None:
                threading.Thread(target=complete_launch_in_background, name="launch-settle", daemon=True).start()
                return {"launch_id": request.launch_id, "pending": True, "tmux_session": request.tmux_session_name, "tmux_window": tmux_window}
            return {"launch_id": request.launch_id, "pending": True, "tmux_session": request.tmux_session_name, "tmux_window": tmux_window}
        fail_launch(
            "broker_metadata",
            e,
            **_tmux_launch_fields(
                deps.tmux_pane_snapshot(tmux_bin, pane_id=tmux_pane_id, window=tmux_window),
                transport="tmux",
                tmux_session=request.tmux_session_name,
                tmux_window=tmux_window,
                tmux_pane_id=tmux_pane_id,
                spawn_nonce=request.spawn_nonce,
            ),
        )

    broker_pid = record_meta_bound(meta)
    if broker_pid is None:
        fail_launch(
            "broker_metadata",
            "tmux launch metadata is missing broker_pid",
            transport="tmux",
            tmux_session=request.tmux_session_name,
            tmux_window=tmux_window,
            tmux_pane_id=tmux_pane_id,
            spawn_nonce=request.spawn_nonce,
            metadata=meta,
        )
    return {"broker_pid": broker_pid, "tmux_session": request.tmux_session_name, "tmux_window": tmux_window}


def _launch_direct_broker(
    request: LaunchProcessRequest,
    *,
    recorder: LaunchAttemptRecorder,
    deps: LaunchProcessDeps,
    fail_launch: Callable[..., NoReturn],
) -> dict[str, Any]:
    try:
        proc = deps.popen(
            request.argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=request.env,
            start_new_session=True,
        )
    except Exception as e:
        fail_launch("broker_spawn", f"spawn failed: {e}", transport="direct")

    try:
        deps.wait_or_raise(proc, label="broker", timeout_s=1.5)
    except Exception as e:
        fail_launch("broker_early_exit", e, transport="direct", broker_pid=int(proc.pid))
    recorder.record("broker_spawned", transport="direct", broker_pid=int(proc.pid))
    if proc.stderr is not None:
        threading.Thread(target=deps.drain_stream, args=(proc.stderr,), daemon=True).start()

    # Prevent zombies when the broker exits.
    threading.Thread(target=proc.wait, daemon=True).start()
    return {"broker_pid": int(proc.pid)}
