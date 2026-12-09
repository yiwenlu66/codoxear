#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import pty
import re
import signal
import socket
import sys
import termios
import threading
import time
import traceback
import tty
from pathlib import Path
from typing import Any

from codoxear.agent_backend import get_agent_backend
from codoxear.agent_backend import normalize_agent_backend
from codoxear.slash_commands import default_slash_commands
from codoxear.slash_commands import slash_commands_for_backend
from codoxear.pi_log import pi_complete_jsonl_offset_before as _pi_complete_jsonl_offset_before
from codoxear import pty_util as _pty_util
from codoxear.broker_launch import SHELL_PRE_EXEC_MARKER
from codoxear.broker_launch import SHELL_PRE_EXEC_MARKER_BYTES
from codoxear.broker_launch import _agent_exec_argv_and_env
from codoxear.broker_launch import _agent_shell_command
from codoxear.broker_launch import _attach_pty_slave
from codoxear.broker_launch import _ensure_pi_approve_args as _ensure_pi_approve_args_impl
from codoxear.broker_launch import _ensure_pi_bridge_args as _ensure_pi_bridge_args_impl
from codoxear.broker_launch import _ensure_pi_session_arg as _ensure_pi_session_arg_impl
from codoxear.broker_launch import _expand_cwd
from codoxear.broker_launch import _pi_active_session_marker_path
from codoxear.broker_launch import _pi_bridge_session_is_live
from codoxear.broker_launch import _read_pi_prompt_receipt
from codoxear.broker_launch import _pi_bridge_extension_path
from codoxear.broker_launch import _pi_new_session_log_path
from codoxear.broker_launch import _pi_session_dir_from_args
from codoxear.broker_launch import _pi_session_dir_name
from codoxear.broker_launch import PiActiveSessionMarkerObserver
from codoxear.broker_launch import _read_pi_active_session_marker_state
from codoxear.broker_launch import _read_pi_active_session_marker
from codoxear.broker_launch import _read_pi_active_session_marker_capability
from codoxear.broker_launch import _read_pi_active_session_run_settings
from codoxear.broker_launch import _read_pi_active_session_commands
from codoxear.broker_launch import _read_pi_bridge_session_name_control
from codoxear.broker_launch import _reset_pi_active_session_marker
from codoxear.broker_launch import _resume_session_id_from_args as _resume_session_id_from_args_impl
from codoxear.broker_launch import _session_log_path_from_args
from codoxear.broker_launch import _shell_argv_for_command as _shell_argv_for_command_impl
from codoxear.broker_launch import _user_shell
from codoxear.broker_launch_record import _broker_launch_record as _broker_launch_record_impl
from codoxear.broker_launch_record import _record_broker_launch_attempt
from codoxear.broker_log_binding import _apply_broker_log_binding_to_state
from codoxear.broker_log_binding import _detach_current_session_binding
from codoxear.broker_log_binding import _detach_trigger_seen
from codoxear.broker_log_binding import _maybe_detach_on_session_switch_trigger
from codoxear.broker_log_binding import _resolve_broker_log_binding
from codoxear.broker_log_binding import _seed_broker_log_state
from codoxear.broker_log_binding import cc_fallback_session_log
from codoxear.broker_log_watcher import _apply_log_objects_to_state
from codoxear.post_log_recovery import compose_post_log_bound_failure_record
from codoxear.post_log_recovery import log_needs_post_log_bound_recovery
from codoxear.broker_log_watcher import _clear_resume_delivery_mute_if_idle
from codoxear.broker_log_watcher import _pop_key_queue_if_idle
from codoxear.broker_metadata import _claimed_log_paths_from_sock_meta
from codoxear.broker_metadata import _write_broker_sidecar_meta
from codoxear.broker_process import _require_proc as _require_proc_impl
from codoxear.broker_process import _set_pdeathsig
from codoxear.codex_live_control import CODEX_LIVE_COMMANDS
from codoxear.codex_live_control import CodexAppServerProcess
from codoxear.codex_live_control import codex_app_server_config_args
from codoxear.codex_live_control import codex_live_control_compatible_args
from codoxear.codex_live_control import codex_thread_name_supported
from codoxear.codex_live_control import read_codex_thread_name
from codoxear.codex_live_control import start_codex_app_server
from codoxear.codex_live_control import stop_codex_app_server
from codoxear.codex_live_control import update_codex_thread_name
from codoxear.codex_live_control import update_codex_thread_settings
from codoxear.broker_control import _handle_broker_control_connection
from codoxear.broker_terminal import _reply_to_terminal_queries
from codoxear.backend_session_name import read_last_backend_session_name
from codoxear.pi_bridge_control import bridge_input_state
from codoxear.pi_bridge_control import PiInputState
from codoxear.pi_bridge_control import set_bridge_session_name
from codoxear.broker_turn_state import INTERRUPT_HINT_TAIL_MAX
from codoxear.broker_turn_state import State
from codoxear.broker_turn_state import _apply_rollout_obj_to_state
from codoxear.broker_turn_state import _close_turn_state
from codoxear.broker_turn_state import _hint_seen_in_new_text
from codoxear.broker_turn_state import _mark_busy_state_idle
from codoxear.broker_turn_state import _mark_explicit_interrupt_request
from codoxear.broker_turn_state import _should_clear_busy_state as _should_clear_busy_state_impl
from codoxear.broker_turn_state import _strip_ansi
from codoxear.broker_turn_state import _update_busy_from_pty_text
from codoxear.broker_turn_state import apply_pi_prompt_receipt
from codoxear.broker_turn_state import latch_quiet_seconds
from codoxear.broker_turn_state import mark_backend_ready
from codoxear.broker_turn_state import send_latch_window_start_ts
from codoxear.cc_live_settings import cc_settings_mtime_ns
from codoxear.cc_live_settings import changed_cc_settings_reasoning_effort
from codoxear.util import default_app_dir as _default_app_dir
from codoxear.util import find_new_session_log as _find_new_session_log
from codoxear.util import iter_session_logs as _iter_session_logs
from codoxear.util import launch_attempts_path as _launch_attempts_path
from codoxear.util import process_group_alive as _process_group_alive
from codoxear.util import proc_find_open_rollout_log as _proc_find_open_rollout_log
from codoxear.util import _paths_match as _paths_match
from codoxear.util import read_jsonl_from_offset as _read_jsonl_from_offset_impl
from codoxear.util import session_id_from_rollout_path as _session_id_from_rollout_path


APP_DIR = _default_app_dir()
SOCK_DIR = APP_DIR / "socks"
LAUNCH_ATTEMPTS_PATH = _launch_attempts_path(APP_DIR)
PROC_ROOT = Path("/proc")

AGENT_BACKEND = normalize_agent_backend(os.environ.get("CODEX_WEB_AGENT_BACKEND"), default="codex")
BACKEND = get_agent_backend(AGENT_BACKEND)
AGENT_BIN = BACKEND.cli_bin()
OWNER_TAG = os.environ.get("CODEX_WEB_OWNER", "")
MODEL_PROVIDER_OVERRIDE = os.environ.get("CODEX_WEB_MODEL_PROVIDER", "").strip()
PREFERRED_AUTH_METHOD_OVERRIDE = os.environ.get("CODEX_WEB_PREFERRED_AUTH_METHOD", "").strip()
MODEL_OVERRIDE = os.environ.get("CODEX_WEB_MODEL", "").strip()
REASONING_EFFORT_OVERRIDE = os.environ.get("CODEX_WEB_REASONING_EFFORT", "").strip().lower()
SERVICE_TIER_OVERRIDE = os.environ.get("CODEX_WEB_SERVICE_TIER", "").strip().lower()
DEFAULT_AGENT_HOME = BACKEND.home()
DEBUG = os.environ.get("CODEX_WEB_BROKER_DEBUG", "0") == "1"
_BUSY_QUIET_RAW = os.environ.get("CODEX_WEB_BUSY_QUIET_SECONDS")
if _BUSY_QUIET_RAW is None or (not _BUSY_QUIET_RAW.strip()):
    _BUSY_QUIET_RAW = "3.0"
BUSY_QUIET_SECONDS = max(float(_BUSY_QUIET_RAW), 0.0)

_FIRST_SEND_QUIET_RAW = os.environ.get("CODEX_WEB_FIRST_SEND_QUIET_SECONDS")
if _FIRST_SEND_QUIET_RAW is None or (not _FIRST_SEND_QUIET_RAW.strip()):
    _FIRST_SEND_QUIET_RAW = "15.0"
FIRST_SEND_QUIET_SECONDS = max(float(_FIRST_SEND_QUIET_RAW), 0.0)

_BUSY_INTERRUPT_GRACE_RAW = os.environ.get("CODEX_WEB_BUSY_INTERRUPT_GRACE_SECONDS")
if _BUSY_INTERRUPT_GRACE_RAW is None or (not _BUSY_INTERRUPT_GRACE_RAW.strip()):
    _BUSY_INTERRUPT_GRACE_RAW = "3.0"
BUSY_INTERRUPT_GRACE_SECONDS = max(float(_BUSY_INTERRUPT_GRACE_RAW), 0.0)

_SHELL_STARTUP_TIMEOUT_RAW = os.environ.get("CODEX_WEB_SHELL_STARTUP_TIMEOUT_SECONDS")
if _SHELL_STARTUP_TIMEOUT_RAW is None or (not _SHELL_STARTUP_TIMEOUT_RAW.strip()):
    _SHELL_STARTUP_TIMEOUT_RAW = "15.0"
SHELL_STARTUP_TIMEOUT_SECONDS = max(float(_SHELL_STARTUP_TIMEOUT_RAW), 0.0)
def _dprint(msg: str) -> None:
    if not DEBUG:
        return
    sys.stderr.write(msg.rstrip("\n") + "\n")
    sys.stderr.flush()


def _now() -> float:
    return time.time()


def _record_launch_attempt(record: dict[str, Any]) -> None:
    _record_broker_launch_attempt(
        record,
        owner_tag=OWNER_TAG,
        launch_attempts_path=LAUNCH_ATTEMPTS_PATH,
        stderr=sys.stderr,
    )


def _broker_launch_record(
    *,
    stage: str,
    error: str,
    cwd: str,
    start_ts: float,
    agent_pid: int | None = None,
    log_path: Path | None = None,
    exit_code: int | None = None,
) -> dict[str, Any]:
    return _broker_launch_record_impl(
        stage=stage,
        error=error,
        cwd=cwd,
        start_ts=start_ts,
        agent_backend=AGENT_BACKEND,
        model_provider=MODEL_PROVIDER_OVERRIDE,
        preferred_auth_method=PREFERRED_AUTH_METHOD_OVERRIDE,
        model=MODEL_OVERRIDE,
        reasoning_effort=REASONING_EFFORT_OVERRIDE,
        service_tier=SERVICE_TIER_OVERRIDE,
        agent_pid=agent_pid,
        log_path=log_path,
        exit_code=exit_code,
    )




















def _resume_session_id_from_args(args: list[str]) -> str | None:
    return _resume_session_id_from_args_impl(args, agent_backend=AGENT_BACKEND)


def _ensure_pi_bridge_args(*, args: list[str], marker_path: Path) -> list[str]:
    return _ensure_pi_bridge_args_impl(args=args, marker_path=marker_path, agent_backend=AGENT_BACKEND)


def _ensure_pi_approve_args(*, args: list[str]) -> list[str]:
    return _ensure_pi_approve_args_impl(args=args, agent_backend=AGENT_BACKEND, agent_bin=AGENT_BIN)


def _ensure_pi_session_arg(*, args: list[str], cwd: str, sessions_dir: Path) -> list[str]:
    return _ensure_pi_session_arg_impl(args=args, cwd=cwd, sessions_dir=sessions_dir, agent_backend=AGENT_BACKEND)


def _shell_argv_for_command(cmd: str) -> list[str]:
    return _shell_argv_for_command_impl(cmd, user_shell=_user_shell)




def _require_proc() -> None:
    _require_proc_impl(proc_root=PROC_ROOT, platform=sys.platform, stderr=sys.stderr)










def _exec_agent(*, cwd: str, agent_args: list[str], pty_slave_path: str | None = None) -> None:
    argv, env = _agent_exec_argv_and_env(agent_bin=AGENT_BIN, agent_args=agent_args)
    os.chdir(cwd)
    if pty_slave_path is not None:
        _attach_pty_slave(pty_slave_path)
    os.execvpe(argv[0], argv, env)


def _exec_agent_via_login_shell(*, cwd: str, agent_args: list[str], pty_slave_path: str) -> None:
    argv, env = _agent_exec_argv_and_env(agent_bin=AGENT_BIN, agent_args=agent_args)
    cmd = _agent_shell_command(argv, pty_slave_path=pty_slave_path)
    shell_argv = _shell_argv_for_command(cmd)
    os.chdir(cwd)
    os.execvpe(shell_argv[0], shell_argv, env)


def _enter_seq_bytes() -> bytes:
    return _seq_bytes(os.environ.get("CODEX_WEB_ENTER_SEQ", "\r"))


def _seq_bytes(raw: str) -> bytes:
    b = _pty_util.seq_bytes(raw)
    return b if b else b"\r"


def _encode_enter() -> bytes:
    b = _enter_seq_bytes()
    if DEBUG:
        _dprint(f"broker: enter_seq={b!r}")
    return b


def _write_all(fd: int, data: bytes) -> None:
    _pty_util.write_all(fd, data)


def _unlink_clean_exit_evidence(sock_path: Path | None, exit_code: int) -> bool:
    """Unlink the control socket and sidecar only after a clean (status 0) agent exit.

    The server's session snapshot reads a vanished socket as the clean-exit
    signal and drops the entry. A nonzero exit (crash, OOM kill, V8 abort,
    signal death) must leave both files so the stale-sidecar path produces a
    lost tombstone and the entry survives for restore.
    """
    if sock_path is None or exit_code != 0:
        return False
    for path in (sock_path, sock_path.with_suffix(".json")):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            traceback.print_exc()
    return True


def _inject(fd: int, *, text: str, suffix: bytes, delay_s: float = 0.05) -> None:
    _pty_util.inject_bracketed_paste(fd, text=text, suffix=suffix, delay_s=delay_s)


def _set_winsize(fd: int, rows: int, cols: int) -> None:
    _pty_util.set_winsize(fd, rows, cols)


def _term_size() -> tuple[int, int]:
    return _pty_util.term_size(sys.stdin)









def _read_jsonl_from_offset(path: Path, offset: int, max_bytes: int = 256 * 1024) -> tuple[list[dict[str, Any]], int]:
    if not path.exists():
        return [], offset
    return _read_jsonl_from_offset_impl(path, offset, max_bytes=max_bytes, advance_on_oversized_unterminated=False)


def _should_clear_busy_state(st: State, now_ts: float) -> bool:
    return _should_clear_busy_state_impl(
        st,
        now_ts,
        busy_quiet_seconds=BUSY_QUIET_SECONDS,
        busy_interrupt_grace_seconds=BUSY_INTERRUPT_GRACE_SECONDS,
        first_send_quiet_seconds=FIRST_SEND_QUIET_SECONDS,
    )










def _observe_shell_pre_exec_marker(st: State, chunk: bytes, *, now_ts: float) -> None:
    if st.shell_pre_exec_marker_seen:
        return
    combined = st.shell_pre_exec_marker_tail + chunk
    if SHELL_PRE_EXEC_MARKER_BYTES in combined:
        st.shell_pre_exec_marker_seen = True
        st.shell_pre_exec_marker_ts = now_ts
        st.shell_pre_exec_marker_tail = b""
        return
    keep = max(len(SHELL_PRE_EXEC_MARKER_BYTES) - 1, 0)
    st.shell_pre_exec_marker_tail = combined[-keep:] if keep else b""


class Broker:
    def __init__(self, *, cwd: str, codex_args: list[str]) -> None:
        self.cwd = cwd
        self.pi_active_session_marker_path = _pi_active_session_marker_path()
        self._pi_active_session_marker_observer = PiActiveSessionMarkerObserver()
        if AGENT_BACKEND == "pi":
            _reset_pi_active_session_marker(self.pi_active_session_marker_path)
        base_args = _ensure_pi_session_arg(args=codex_args, cwd=self.cwd, sessions_dir=BACKEND.sessions_dir())
        base_args = _ensure_pi_bridge_args(args=base_args, marker_path=self.pi_active_session_marker_path)
        base_args = _ensure_pi_approve_args(args=base_args)
        # Headless web sessions need different defaults for robust injection and log discovery.
        # These flags are only for the interactive Codex CLI.
        if OWNER_TAG == "web" and AGENT_BACKEND == "codex":
            forced = ["-c", "disable_response_storage=false", "-c", "disable_paste_burst=true"]
            self.codex_args = forced + base_args
        else:
            self.codex_args = base_args
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.state: State | None = None
        self._emulate_terminal = (os.environ.get("CODEX_WEB_EMULATE_TERMINAL", "0") == "1") or (not sys.stdin.isatty())
        self._term_query_buf = b""
        self._stdin_termios: list[Any] | None = None
        self._codex_app_server: CodexAppServerProcess | None = None
        self._codex_name_control = False

        self.codex_home = DEFAULT_AGENT_HOME
        self.sessions_dir = BACKEND.sessions_dir()
        self._cc_settings_path = self.codex_home / "settings.json"
        # Settings present before launch are launch defaults, not evidence that
        # this session changed effort. Only a later revision may replace the
        # explicit --effort/launch value in the sidecar.
        self._cc_settings_mtime_ns = cc_settings_mtime_ns(self._cc_settings_path) if AGENT_BACKEND == "cc" else None
        resume_env = str(os.environ.get("CODEX_WEB_RESUME_SESSION_ID") or "").strip()
        self._resume_session_id = resume_env or _resume_session_id_from_args(self.codex_args)

    def _headless_launch_uses_login_shell(self) -> bool:
        """Only non-Codex web launches need shell profile initialization."""
        return OWNER_TAG == "web" and AGENT_BACKEND != "codex"

    def _launch_agent_process(self, *, headless: bool, pty_slave_path: str | None = None) -> None:
        if headless and self._headless_launch_uses_login_shell():
            if not pty_slave_path:
                raise RuntimeError("pty_slave_path required for login-shell headless launch")
            _exec_agent_via_login_shell(cwd=self.cwd, agent_args=self.codex_args, pty_slave_path=pty_slave_path)
            return
        _exec_agent(cwd=self.cwd, agent_args=self.codex_args, pty_slave_path=pty_slave_path if headless else None)

    def _stop_codex_app_server(self) -> None:
        server = getattr(self, "_codex_app_server", None)
        self._codex_app_server = None
        stop_codex_app_server(server)

    def _prepare_codex_live_control(self) -> None:
        if AGENT_BACKEND != "codex" or not codex_live_control_compatible_args(self.codex_args):
            return
        socket_path = SOCK_DIR / "private" / f"codex-app-server-{os.getpid()}.sock"
        server, error = start_codex_app_server(
            agent_bin=AGENT_BIN,
            cwd=self.cwd,
            codex_home=self.codex_home,
            socket_path=socket_path,
            shell_argv_for_command=_shell_argv_for_command,
            config_args=codex_app_server_config_args(self.codex_args),
            environ=dict(os.environ),
            preexec_fn=lambda: _set_pdeathsig(signal.SIGHUP),
        )
        if server is None:
            sys.stderr.write(f"warning: Codex live model control unavailable: {error or 'app-server startup failed'}\n")
            sys.stderr.flush()
            return
        self._codex_app_server = server
        self.codex_args = ["--remote", f"unix://{socket_path}", *self.codex_args]
        try:
            self._codex_name_control = codex_thread_name_supported(server.socket_path)
        except Exception:
            # A probe failure is a capability failure, never a launch failure.
            self._codex_name_control = False

    def _update_codex_live_settings(
        self,
        *,
        thread_id: str,
        model: str | None,
        effort: str | None,
    ) -> dict[str, Any]:
        server = getattr(self, "_codex_app_server", None)
        if server is None:
            raise RuntimeError("Codex live settings are unavailable for this session")
        return update_codex_thread_settings(
            server.socket_path,
            thread_id=thread_id,
            model=model,
            effort=effort,
        )

    def _set_session_name(self, *, name: str, thread_id: str) -> dict[str, Any]:
        """Write the codoxear session name into the backend process.

        This is a projection of the alias store, never a second authority: the
        reply says exactly what happened so the rename response can report an
        honest failure instead of claiming a title changed.
        """
        with self._lock:
            st = self.state
            if st is None:
                return {"ok": False, "backend": AGENT_BACKEND, "reason": "no-state"}
            current_thread = str(st.session_id or "")
            session_control = bool(st.session_name_control)
            fd = st.pty_master_fd
            pid = int(st.codex_pid)
            busy = bool(st.busy or st.turn_open or st.pending_calls)
            ready = st.backend_ready_ts > 0.0
        # ``thread_id`` is the server's snapshot of the transcript, which lags this
        # broker's live value while a transcript rebinds (Pi's first-message bind,
        # /new, resume). The name belongs to the session, not to one transcript,
        # so naming the live conversation is correct; each success reply carries
        # ``thread_id`` = the transcript actually named, so the server records the
        # real identity instead of the stale one it asked about.
        if not session_control:
            return {"ok": False, "backend": AGENT_BACKEND, "unsupported": True, "reason": "unsupported"}
        if AGENT_BACKEND == "pi":
            try:
                reply = set_bridge_session_name(self.pi_active_session_marker_path, name, expected_pid=pid)
            except Exception as exc:
                # A bridge that cannot answer inside its short deadline is not a
                # broken rename: Pi is still starting up, or its loop is busy.
                # The alias is already saved, and the server retries the
                # projection, so report the attempt as unsettled rather than
                # failed.
                return {
                    "pending": True,
                    "backend": "pi",
                    "reason": "pending",
                    "detail": f"{type(exc).__name__}: {exc}",
                    "thread_id": current_thread,
                }
            if reply.get("ok") is not True:
                return {
                    "ok": False,
                    "backend": "pi",
                    "reason": "transport",
                    "detail": str(reply.get("error") or "bridge unavailable"),
                }
            effective = reply.get("name") if isinstance(reply.get("name"), str) else name
            with self._lock:
                st_name = self.state
                if st_name is not None:
                    st_name.backend_session_name = effective
            self._write_meta()
            return {"ok": True, "backend": "pi", "name": effective, "thread_id": current_thread}
        if AGENT_BACKEND == "codex":
            server = self._codex_app_server
            if server is None:
                return {"ok": False, "backend": "codex", "unsupported": True, "reason": "unsupported"}
            if not name:
                # The TUI refuses empty titles; report the limit instead of
                # leaving the old title in place silently.
                return {"ok": False, "backend": "codex", "reason": "unsupported-clear"}
            if not current_thread:
                return {"ok": False, "backend": "codex", "reason": "no-thread"}
            try:
                update_codex_thread_name(server.socket_path, thread_id=current_thread, name=name)
            except Exception as exc:
                return {"ok": False, "backend": "codex", "reason": "transport", "detail": str(exc)}
            with self._lock:
                st_name = self.state
                if st_name is not None:
                    st_name.backend_session_name = name
            self._write_meta()
            return {"ok": True, "backend": "codex", "name": name, "thread_id": current_thread}
        if AGENT_BACKEND == "cc":
            if not name:
                # Claude Code has no clear path; the title it owns stays.
                return {"ok": False, "backend": "cc", "reason": "unsupported-clear"}
            if busy or not ready or fd is None:
                with self._lock:
                    st_pending = self.state
                    if st_pending is not None:
                        st_pending.pending_session_name = name
                        st_pending.pending_session_name_ts = _now()
                return {"ok": True, "backend": "cc", "pending": True, "thread_id": current_thread}
            try:
                _inject(fd, text=f"/rename {name}", suffix=_encode_enter())
            except Exception as exc:
                return {"ok": False, "backend": "cc", "reason": "transport", "detail": str(exc)}
            with self._lock:
                st_name = self.state
                if st_name is not None:
                    st_name.backend_session_name = name
            return {"ok": True, "backend": "cc", "accepted": True, "thread_id": current_thread}
        return {"ok": False, "backend": AGENT_BACKEND, "unsupported": True, "reason": "unsupported"}

    def _apply_pending_session_name(self) -> None:
        """Write a held Claude Code title once the TUI is at its editor."""
        if AGENT_BACKEND != "cc":
            return
        fd: int | None = None
        name: str | None = None
        with self._lock:
            st = self.state
            if st is None or st.pending_session_name is None:
                return
            if st.backend_ready_ts <= 0.0:
                return
            if st.busy or st.turn_open or st.pending_calls:
                return
            fd = st.pty_master_fd
            name = st.pending_session_name
            st.pending_session_name = None
            st.pending_session_name_ts = 0.0
        if fd is None or not name:
            return
        try:
            _inject(fd, text=f"/rename {name}", suffix=_encode_enter())
        except Exception:
            # A swallowed native command is a missing title, not a broken session.
            pass

    def _observe_bind_session_name(self, *, log_path: Path) -> None:
        """Seed the backend's own session name when a transcript binds.

        The incremental watcher starts at the end of the file, so a title set
        before codoxear attached (a terminal ``/name``) would otherwise never be
        observed. Codex keeps its title in the app-server, not the rollout.
        """
        observed: str | None = read_last_backend_session_name(log_path, AGENT_BACKEND)
        if observed is None and AGENT_BACKEND == "codex":
            server = self._codex_app_server
            if server is None or not self._codex_name_control:
                return
            with self._lock:
                st = self.state
                thread_id = str(st.session_id or "") if st is not None else ""
            if not thread_id:
                return
            observed = read_codex_thread_name(server.socket_path, thread_id=thread_id)
        if observed is None:
            return
        changed = False
        with self._lock:
            st = self.state
            if st is not None and st.backend_session_name != observed:
                st.backend_session_name = observed
                changed = True
        if changed:
            self._write_meta()

    def _teardown_managed_process_group(self, *, wait_seconds: float = 1.0) -> None:
        self._stop.set()
        with self._lock:
            st = self.state
        if not st:
            self._stop_codex_app_server()
            return
        root_pid = int(st.codex_pid)
        if _process_group_alive(root_pid):
            try:
                os.killpg(root_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = _now() + max(wait_seconds, 0.0)
            while _process_group_alive(root_pid):
                if _now() >= deadline:
                    break
                time.sleep(0.05)
            if _process_group_alive(root_pid):
                try:
                    os.killpg(root_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self._stop_codex_app_server()

    def _refresh_cc_live_effort(self) -> None:
        """Publish a post-launch Claude ``/effort`` change through the sidecar.

        Claude Code's transcript records model evidence but no effort field.
        Its interactive effort control persists the selected level in
        ``CLAUDE_CONFIG_DIR/settings.json``. The mtime boundary prevents an
        old global preference from overriding a session's launch ``--effort``;
        a new file revision is live evidence for the current CLI process.
        """
        if AGENT_BACKEND != "cc":
            return
        current_mtime_ns, effort = changed_cc_settings_reasoning_effort(
            self._cc_settings_path,
            previous_mtime_ns=self._cc_settings_mtime_ns,
        )
        self._cc_settings_mtime_ns = current_mtime_ns
        if effort is None:
            return
        changed = False
        with self._lock:
            st = self.state
            if st is None:
                return
            live_settings = dict(st.live_run_settings or {})
            if st.reasoning_effort != effort:
                st.reasoning_effort = effort
                changed = True
            if live_settings.get("reasoning_effort") != effort:
                live_settings["reasoning_effort"] = effort
                st.live_run_settings = live_settings
                changed = True
        if changed:
            self._write_meta()

    def _refresh_pi_active_session_observability(self, *, process_pid: int) -> None:
        if AGENT_BACKEND != "pi":
            return
        state = _read_pi_active_session_marker_state(
            self.pi_active_session_marker_path,
            sessions_dir=self.sessions_dir,
            process_pid=process_pid,
        )
        for message in self._pi_active_session_marker_observer.observe(state):
            sys.stderr.write(f"info: {message}\n")
            sys.stderr.flush()
        if _pi_bridge_session_is_live(
            self.pi_active_session_marker_path,
            sessions_dir=self.sessions_dir,
            process_pid=process_pid,
        ):
            # The bridge marker proves the Pi UI is up and reading stdin, so a
            # send injected earlier is only now being offered to the backend.
            with self._lock:
                st = self.state
                if st is not None:
                    mark_backend_ready(st, _now())

    def _discover_log_watcher(self) -> None:
        try:
            while not self._stop.is_set():
                self._refresh_cc_live_effort()
                with self._lock:
                    st = self.state
                    if not st:
                        return
                    current_log_path = st.log_path
                    current_session_id = st.session_id
                    current_last_rollout_path = st.last_rollout_path
                    declared_log_path = st.declared_log_path
                    root_pid = int(st.codex_pid)
                    ignored_paths = set(st.ignored_rollout_paths)
                if root_pid > 0:
                    if AGENT_BACKEND == "pi":
                        self._refresh_pi_active_session_observability(process_pid=root_pid)
                        # The live bridge marker is authoritative over the launch-intent
                        # declared log: after /new the active session moves to a new log
                        # while declared_log_path still points at the old one, and
                        # asserting the stale declared log first would fight the marker
                        # every scan (the old/new oscillation). Read the marker first.
                        marker_lp = _read_pi_active_session_marker(
                            self.pi_active_session_marker_path,
                            sessions_dir=self.sessions_dir,
                        )
                        marker_live = bool(
                            marker_lp is not None
                            and marker_lp.exists()
                            and declared_log_path is not None
                            and not _paths_match(marker_lp, declared_log_path)
                        )
                        if declared_log_path is not None and declared_log_path.exists() and not marker_live:
                            if (
                                current_log_path is None
                                or (not _paths_match(declared_log_path, current_log_path))
                                or current_session_id is None
                                or current_last_rollout_path is None
                                or (not _paths_match(current_last_rollout_path, declared_log_path))
                            ):
                                self._maybe_register_or_switch_rollout(log_path=declared_log_path)
                                time.sleep(0.25)
                                continue
                        lp = marker_lp
                        capability = _read_pi_active_session_marker_capability(
                            self.pi_active_session_marker_path,
                            sessions_dir=self.sessions_dir,
                            process_pid=root_pid,
                        )
                        name_control = _read_pi_bridge_session_name_control(
                            self.pi_active_session_marker_path,
                            process_pid=root_pid,
                        )
                        commands = _read_pi_active_session_commands(
                            self.pi_active_session_marker_path,
                            sessions_dir=self.sessions_dir,
                            process_pid=root_pid,
                        )
                        live_settings = _read_pi_active_session_run_settings(
                            self.pi_active_session_marker_path,
                            process_pid=root_pid,
                        )
                        capability_changed = False
                        with self._lock:
                            st_cap = self.state
                            if st_cap is not None:
                                next_commands = slash_commands_for_backend("pi", commands, pi_bridge_capable=capability)
                                if st_cap.pi_thinking_command != capability or st_cap.slash_commands != next_commands:
                                    st_cap.pi_thinking_command = capability
                                    st_cap.slash_commands = next_commands
                                    capability_changed = True
                                if st_cap.session_name_control != name_control:
                                    st_cap.session_name_control = name_control
                                    capability_changed = True
                                if isinstance(live_settings, dict):
                                    for k, attr in (("model_provider", "model_provider"), ("model", "model"), ("reasoning_effort", "reasoning_effort")):
                                        v = live_settings.get(k)
                                        if isinstance(v, str) and getattr(st_cap, attr) != v:
                                            setattr(st_cap, attr, v)
                                            capability_changed = True
                                    # Mark the settings as live (bridge-sourced) so the
                                    # listing prefers them over a stale log replay: the
                                    # terminal's latest thinking/model change may not be
                                    # in the log yet, so the live bridge value is authoritative.
                                    live_marker = {k: v for k, v in live_settings.items() if isinstance(v, str) and v}
                                    if live_marker and getattr(st_cap, "live_run_settings", None) != live_marker:
                                        st_cap.live_run_settings = live_marker
                                        capability_changed = True
                        if capability_changed:
                            self._write_meta()
                        if lp is not None and lp.exists():
                            if current_log_path is None or (not _paths_match(lp, current_log_path)):
                                self._maybe_register_or_switch_rollout(log_path=lp)
                                time.sleep(0.25)
                                continue
                    else:
                        lp = _proc_find_open_rollout_log(
                            proc_root=PROC_ROOT,
                            root_pid=root_pid,
                            agent_backend=AGENT_BACKEND,
                            cwd=self.cwd,
                            ignored_paths=ignored_paths,
                        )
                        app_server = getattr(self, "_codex_app_server", None)
                        if lp is None and AGENT_BACKEND == "codex" and app_server is not None:
                            lp = _proc_find_open_rollout_log(
                                proc_root=PROC_ROOT,
                                root_pid=int(app_server.process.pid),
                                agent_backend=AGENT_BACKEND,
                                cwd=self.cwd,
                                ignored_paths=ignored_paths,
                            )
                        if lp and lp.exists():
                            if current_log_path is None or (not _paths_match(lp, current_log_path)):
                                self._maybe_register_or_switch_rollout(log_path=lp)
                                time.sleep(0.25)
                                continue
                        if AGENT_BACKEND == "cc" and current_log_path is None:
                            fallback = cc_fallback_session_log(
                                sessions_dir=self.sessions_dir,
                                cwd=self.cwd,
                                after_ts=st.start_ts,
                                preexisting=st.known_rollout_paths,
                                exclude_paths=ignored_paths,
                                find_new_session_log_func=_find_new_session_log,
                            )
                            if fallback is not None:
                                self._maybe_register_or_switch_rollout(log_path=fallback.log_path)
                                time.sleep(0.25)
                                continue
                    # Exit early if Codex is gone.
                    try:
                        wpid, _status = os.waitpid(root_pid, os.WNOHANG)
                        if wpid == root_pid:
                            return
                    except ChildProcessError:
                        return
                    except Exception:
                        raise
                time.sleep(0.25)
        except Exception:
            sys.stderr.write(f"error: log discover watcher crashed: {traceback.format_exc()}\n")
            try:
                self._teardown_managed_process_group()
            except Exception:
                traceback.print_exc()

    def _register_from_log(self, *, log_path: Path) -> bool:
        sid = self._session_id_from_rollout_path(log_path)
        if sid is None:
            raise RuntimeError(f"unable to determine session_id from rollout filename: {log_path}")
        if not sid:
            _dprint(f"broker: register_from_log: no session id: {log_path}")
            return False

        try:
            raw_off = int(log_path.stat().st_size)
        except Exception:
            raw_off = 0
        if AGENT_BACKEND == "pi" and raw_off > 0:
            try:
                off = _pi_complete_jsonl_offset_before(log_path, raw_off)
            except Exception:
                off = 0
        else:
            off = raw_off

        headless = (OWNER_TAG == "web")
        sock_path = SOCK_DIR / f"{sid}-{os.getpid()}.sock"
        with self._lock:
            st = self.state
            if not st:
                return False
            st.log_path = log_path
            st.session_id = sid
            if not headless:
                st.sock_path = sock_path
            st.log_off = off

        _dprint(f"broker: registered session_id={sid} log_path={log_path} sock_path={sock_path}")
        self._write_meta()
        if not headless:
            threading.Thread(target=self._sock_server, daemon=True).start()
            threading.Thread(target=self._log_watcher, daemon=True).start()
        return True

    def _maybe_reply_to_terminal_queries(self, *, fd: int, b: bytes) -> None:
        if not self._emulate_terminal:
            return
        self._term_query_buf = _reply_to_terminal_queries(
            term_query_buf=self._term_query_buf,
            fd=fd,
            chunk=b,
            write_all=_write_all,
        )

    def _pty_to_stdout(self) -> None:
        st = self.state
        if not st:
            return
        fd = st.pty_master_fd
        out_fd = sys.stdout.fileno()
        while not self._stop.is_set():
            try:
                b = os.read(fd, 4096)
                if not b:
                    break
                _write_all(out_fd, b)
                self._maybe_reply_to_terminal_queries(fd=fd, b=b)
                s = b.decode("utf-8", errors="replace")
                if s:
                    with self._lock:
                        st2 = self.state
                        if st2:
                            now_ts = _now()
                            _observe_shell_pre_exec_marker(st2, b, now_ts=now_ts)
                            visible = s.replace(SHELL_PRE_EXEC_MARKER, "")
                            st2.output_tail = (st2.output_tail + visible)[-st2.output_tail_max :]
                            _update_busy_from_pty_text(st2, visible, now_ts=now_ts)
                            cleaned = _strip_ansi(visible)
                            tail = st2.detach_trigger_tail
                            st2.detach_trigger_tail = (tail + cleaned)[-st2.detach_trigger_tail_max :]
                            if _maybe_detach_on_session_switch_trigger(st=st2, tail=tail, cleaned=cleaned, agent_backend=AGENT_BACKEND):
                                self._write_meta()
            except OSError:
                break

    def _startup_output_to_state(self, fd: int) -> None:
        try:
            while not self._stop.is_set():
                try:
                    b = os.read(fd, 4096)
                except OSError:
                    break
                if not b:
                    break
                s = b.decode("utf-8", errors="replace")
                if not s:
                    continue
                with self._lock:
                    st = self.state
                    if st and not st.shell_pre_exec_marker_seen and st.log_path is None:
                        st.output_tail = (st.output_tail + s)[-st.output_tail_max :]
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def _shell_startup_watchdog(self) -> None:
        if OWNER_TAG != "web" or SHELL_STARTUP_TIMEOUT_SECONDS <= 0 or not self._headless_launch_uses_login_shell():
            return
        deadline = _now() + SHELL_STARTUP_TIMEOUT_SECONDS
        while not self._stop.is_set():
            now_ts = _now()
            with self._lock:
                st = self.state
                if not st:
                    return
                if st.shell_pre_exec_marker_seen or st.log_path is not None:
                    return
                root_pid = int(st.codex_pid)
                start_ts = st.start_ts
                cwd = st.cwd
                output_tail = st.output_tail[-4000:]
            if now_ts >= deadline:
                _record_launch_attempt(
                    {
                        **_broker_launch_record(
                            stage="shell_startup",
                            error=f"{AGENT_BIN} shell startup did not reach agent exec within {SHELL_STARTUP_TIMEOUT_SECONDS:.1f}s",
                            cwd=cwd,
                            start_ts=start_ts,
                            agent_pid=root_pid,
                        ),
                        "pty_tail": output_tail,
                    }
                )
                with self._lock:
                    if self.state:
                        self.state.prelog_failure_recorded = True
                self._teardown_managed_process_group()
                return
            if not _process_group_alive(root_pid):
                return
            time.sleep(min(0.1, max(deadline - now_ts, 0.0)))

    def _stdin_to_pty(self) -> None:
        st = self.state
        if not st:
            return
        in_fd = sys.stdin.fileno()
        fd = st.pty_master_fd
        while not self._stop.is_set():
            try:
                b = os.read(in_fd, 4096)
                if not b:
                    with self._lock:
                        if self.state:
                            self.state.stdin_eof = True
                    self._stop.set()
                    break
                with self._lock:
                    st2 = self.state
                    if not st2:
                        continue
                    st2.last_local_input_ts = _now()
                    try:
                        _write_all(fd, b)
                    except OSError:
                        break
            except OSError:
                break

    def _probe_pi_input_state(self) -> PiInputState | None:
        """Ask the live Pi bridge about its dialog/editor state, or ``None``.

        Never raises and never blocks a judgement: a probe that cannot answer is
        "no evidence", which is the fail-closed direction.
        """
        if AGENT_BACKEND != "pi":
            return None
        with self._lock:
            st = self.state
            pid = st.codex_pid if st else 0
        if not pid:
            return None
        try:
            return bridge_input_state(self.pi_active_session_marker_path, expected_pid=pid, timeout_s=0.4)
        except Exception:
            return None

    def _probe_editor_before_judging(self, now_ts: float) -> str | None:
        """Read Pi's editor once, just before a silent latch would be judged.

        The probe is deferred until the quiet window has already elapsed, so a
        slow backend preflight costs exactly one probe instead of one per sweep
        tick. ``None`` (no probe, or a probe that could not answer) carries no
        evidence either way.
        """
        if AGENT_BACKEND != "pi":
            return None
        with self._lock:
            st = self.state
            if not st or not st.send_latch_id or st.send_latch_accepted:
                return None
            # A dialog seen at injection is already proof; nothing to ask.
            if st.send_latch_ui_prompt_at_send or st.send_latch_editor_probe_done:
                return None
            window_start_ts = send_latch_window_start_ts(st)
            if window_start_ts is None:
                return None
            quiet_seconds = latch_quiet_seconds(
                st,
                busy_quiet_seconds=BUSY_QUIET_SECONDS,
                first_send_quiet_seconds=FIRST_SEND_QUIET_SECONDS,
            )
            if (now_ts - window_start_ts) < quiet_seconds:
                return None
            st.send_latch_editor_probe_done = True
            send_id = st.send_latch_id
        probed = self._probe_pi_input_state()
        if probed is None:
            detail = "unavailable"
        elif probed.ui_prompt_open:
            detail = "ui-prompt"
        elif not probed.editor_text:
            detail = "empty"
        else:
            detail = "text-present"
        print(f"send-latch: editor probe {detail} (send_id={send_id})", file=sys.stderr, flush=True)
        return probed.editor_text if probed is not None else None

    def _mark_idle_if_quiet(self) -> None:
        now_ts = _now()
        # The editor read is the only positive non-delivery evidence a silent
        # latch can still acquire, and it must happen before the state lock.
        editor_text = self._probe_editor_before_judging(now_ts)
        published: dict[str, Any] | None = None
        with self._lock:
            st = self.state
            if st and AGENT_BACKEND == "pi" and st.send_latch_id and not st.send_latch_accepted:
                # Read before judging silence, including when no log exists.
                apply_pi_prompt_receipt(st, _read_pi_prompt_receipt(
                    self.pi_active_session_marker_path, process_pid=st.codex_pid,
                ))
            if st and _should_clear_busy_state(st, now_ts):
                previous_verdict = st.send_verdict
                _mark_busy_state_idle(st, now_ts, editor_text=editor_text)
                if st.send_verdict is not previous_verdict and isinstance(st.send_verdict, dict):
                    published = dict(st.send_verdict)
        if published is not None:
            # The audit trail for "how often does the broker judge silence?".
            # `unconfirmed` is the honest claim silence supports; only
            # `undelivered` (positive proof) reaches the browser's give-back.
            print(
                "send-verdict: {verdict} reason={reason} send_id={send_id}".format(
                    verdict=published.get("verdict"),
                    reason=published.get("reason"),
                    send_id=published.get("send_id"),
                ),
                file=sys.stderr,
                flush=True,
            )
        self._apply_pending_session_name()

    def _log_watcher(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                st = self.state
                if not st or not st.log_path:
                    pass
                else:
                    log_path = st.log_path
                    off = st.log_off
            if not st or not st.log_path:
                # No session log is bound yet (a fresh Pi session creates its log
                # at the first assistant row). A send the backend swallowed leaves
                # the latch with no log or PTY activity to re-evaluate it, so the
                # sweep runs on the timer here too.
                self._mark_idle_if_quiet()
                time.sleep(0.25)
                continue

            objs, new_off = _read_jsonl_from_offset(log_path, off, max_bytes=256 * 1024)
            def maybe_drain_one_if_idle() -> None:
                with self._lock:
                    st3 = self.state
                    if not st3:
                        return
                    fd, kq = _pop_key_queue_if_idle(st3)
                if fd is None:
                    return
                for b in kq:
                    try:
                        _write_all(fd, b)
                    except Exception:
                        break

            def maybe_clear_resume_delivery_mute() -> None:
                clear_meta = False
                with self._lock:
                    st3 = self.state
                    if st3:
                        clear_meta = _clear_resume_delivery_mute_if_idle(st3)
                if clear_meta:
                    self._write_meta()

            with self._lock:
                st_check = self.state
                batch_still_current = bool(st_check and st_check.log_path is not None and _paths_match(st_check.log_path, log_path) and st_check.log_off == off)
            if not batch_still_current:
                continue

            if new_off == off:
                self._mark_idle_if_quiet()
                maybe_clear_resume_delivery_mute()
                maybe_drain_one_if_idle()
                time.sleep(0.25)
                continue

            with self._lock:
                st2 = self.state
                if not st2 or st2.log_path is None or (not _paths_match(st2.log_path, log_path)) or st2.log_off != off:
                    continue
                meta_changed = _apply_log_objects_to_state(st2, objs, now=_now)
                st2.log_off = new_off
            if meta_changed:
                self._write_meta()

            self._mark_idle_if_quiet()
            maybe_clear_resume_delivery_mute()
            maybe_drain_one_if_idle()

    def _write_meta(self) -> None:
        st = self.state
        if not st or not st.sock_path:
            return
        # Live run settings from the bridge caps win over launch args when set:
        # a running session reports its own current model/effort, so the sidecar
        # stays current and the server never needs a log replay for a live session.
        live_model_provider = getattr(st, "model_provider", None) or MODEL_PROVIDER_OVERRIDE
        live_model = getattr(st, "model", None) or MODEL_OVERRIDE
        live_effort = getattr(st, "reasoning_effort", None) or REASONING_EFFORT_OVERRIDE
        _write_broker_sidecar_meta(
            st,
            sock_dir=SOCK_DIR,
            owner_tag=OWNER_TAG,
            agent_backend=AGENT_BACKEND,
            model_provider=live_model_provider,
            preferred_auth_method=PREFERRED_AUTH_METHOD_OVERRIDE,
            model=live_model,
            reasoning_effort=live_effort,
            service_tier=SERVICE_TIER_OVERRIDE,
        )

    def _sock_server(self) -> None:
        st = self.state
        if not st or not st.sock_path:
            return
        SOCK_DIR.mkdir(parents=True, exist_ok=True)
        if st.sock_path.exists():
            st.sock_path.unlink()
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(str(st.sock_path))
        os.chmod(st.sock_path, 0o600)
        s.listen(20)
        s.settimeout(0.5)

        while not self._stop.is_set():
            try:
                conn, _ = s.accept()
            except socket.timeout:
                continue
            except Exception:
                sys.stderr.write(f"error: broker socket server crashed: {traceback.format_exc()}\n")
                try:
                    self._teardown_managed_process_group()
                except Exception:
                    traceback.print_exc()
                break
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

        s.close()

    def _handle_conn(self, conn: socket.socket) -> None:
        _handle_broker_control_connection(
            conn,
            lock=self._lock,
            get_state=lambda: self.state,
            seq_bytes=_seq_bytes,
            encode_enter=_encode_enter,
            write_all=_write_all,
            inject=_inject,
            now=_now,
            teardown_managed_process_group=self._teardown_managed_process_group,
            update_codex_settings=(
                self._update_codex_live_settings
                if getattr(self, "_codex_app_server", None) is not None
                else None
            ),
            set_session_name=self._set_session_name,
            probe_input_state=self._probe_pi_input_state,
        )

    def _session_id_from_rollout_path(self, log_path: Path) -> str | None:
        # Codex stores rollout logs under date-based directories (e.g. ~/.codex/sessions/2026/01/22/rollout-...-<id>.jsonl),
        # so path components are not a stable session id. Extract the id from the filename.
        return _session_id_from_rollout_path(log_path)

    def _maybe_register_or_switch_rollout(self, *, log_path: Path) -> None:
        binding = _resolve_broker_log_binding(
            log_path=log_path,
            sessions_dir=self.sessions_dir,
            agent_backend=AGENT_BACKEND,
            session_id_from_rollout_path=self._session_id_from_rollout_path,
        )
        if binding is None:
            return
        seed = _seed_broker_log_state(log_path=binding.log_path, agent_backend=AGENT_BACKEND)

        with self._lock:
            st = self.state
            if not st:
                return
            result = _apply_broker_log_binding_to_state(st, binding=binding, seed=seed, now_ts=_now())
            if result is None:
                return

        if not result.have_sock:
            try:
                self._register_from_log(log_path=binding.log_path)
            except Exception:
                _dprint(f"broker: register_from_rollout failed: {traceback.format_exc()}")
                return
        elif result.previous_log_path is None or not _paths_match(result.previous_log_path, binding.log_path):
            self._write_meta()
        self._observe_bind_session_name(log_path=binding.log_path)

    def run(self) -> int:
        """Run the broker lifecycle for this configured agent process.

        Inputs come from the ``Broker`` instance: launch arguments, cwd,
        backend/owner settings, terminal-emulation mode, and the broker-owned
        app-server configuration. The method creates the PTY and child process,
        starts socket/terminal/log watcher threads, waits for the child, records
        applicable web-launch failures, and removes broker runtime artifacts.

        Returns:
            The agent child process's exit status (or the signal-style status).

        State touched:
            Updates ``self.state``, ``self._stop``, and ``self._stdin_termios``;
            writes broker metadata and launch-ledger records; and creates the
            control socket and its metadata sidecar.

        Teardown contract (the server's session snapshot depends on it): the
        socket and sidecar are unlinked **only when the agent exited with
        status 0**. A nonzero status (crash, OOM kill, V8 abort, signal death)
        leaves both files so the server's stale-sidecar path produces a lost
        tombstone and the session's snapshot entry survives for restore. A
        SIGHUP (closed terminal tab / tmux window) has no handler, so the
        broker dies without reaching this teardown and likewise leaves the
        files — the same, safe direction. Only a zero exit erases its own
        evidence, which is what distinguishes a deliberate close from death.
        """
        rows, cols = _term_size()
        _require_proc()

        if AGENT_BACKEND == "cc" and OWNER_TAG == "web":
            os.environ.setdefault("CODEX_WEB_CC_SUBAGENT_RUNS_ROOT", str(APP_DIR / "cc-subagent-runs"))
            os.environ["CODEX_WEB_CC_SUBAGENT_BROKER_PID"] = str(os.getpid())

        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._prepare_codex_live_control()
        start_ts = _now()
        prelaunch_rollout_paths: set[Path] = set()
        if AGENT_BACKEND == "cc":
            # The set exists so a launch never binds a log that predates it, and
            # only the Claude Code fallback reads it (``cc_fallback_session_log``;
            # Pi binds through the declared path or an open file descriptor).
            # When the argv already names an existing transcript (resume) the
            # binding is unambiguous, so the walk is skipped as well.
            declared_prelaunch_log = _session_log_path_from_args(
                args=self.codex_args,
                agent_backend=AGENT_BACKEND,
                sessions_dir=self.sessions_dir,
            )
            if not (declared_prelaunch_log is not None and declared_prelaunch_log.exists()):
                prelaunch_rollout_paths = set(_iter_session_logs(self.sessions_dir, agent_backend=AGENT_BACKEND))
        headless = (OWNER_TAG == "web")
        local_terminal = (not self._emulate_terminal) and sys.stdin.isatty()

        startup_pipe_read: int | None = None
        pty_slave_fd: int | None = None
        try:
            if headless:
                master_fd, pty_slave_fd = pty.openpty()
                pty_slave_path = os.ttyname(pty_slave_fd)
                startup_pipe_read, startup_pipe_write = os.pipe()
                pid = os.fork()
                if pid == 0:
                    try:
                        _set_pdeathsig(signal.SIGHUP)
                        os.setsid()
                        os.close(startup_pipe_read)
                        os.close(master_fd)
                        devnull_fd = os.open(os.devnull, os.O_RDONLY)
                        try:
                            os.dup2(devnull_fd, 0)
                        finally:
                            if devnull_fd > 2:
                                os.close(devnull_fd)
                        os.dup2(startup_pipe_write, 1)
                        os.dup2(startup_pipe_write, 2)
                        if startup_pipe_write > 2:
                            os.close(startup_pipe_write)
                        if pty_slave_fd > 2:
                            os.close(pty_slave_fd)
                        term_raw = os.environ.get("TERM")
                        term = str(term_raw).strip() if term_raw is not None else ""
                        if not term:
                            term = "xterm-256color"
                        os.environ.setdefault("TERM", term)
                        os.environ["COLUMNS"] = str(cols)
                        os.environ["LINES"] = str(rows)
                        os.environ[BACKEND.home_env_var] = str(self.codex_home)
                        self._launch_agent_process(headless=headless, pty_slave_path=pty_slave_path)
                    except Exception:
                        traceback.print_exc()
                        os._exit(127)
                os.close(startup_pipe_write)
            else:
                pid, master_fd = pty.fork()
                if pid == 0:
                    try:
                        _set_pdeathsig(signal.SIGHUP)
                        term_raw = os.environ.get("TERM")
                        term = str(term_raw).strip() if term_raw is not None else ""
                        if not term:
                            term = "xterm-256color"
                        os.environ.setdefault("TERM", term)
                        os.environ["COLUMNS"] = str(cols)
                        os.environ["LINES"] = str(rows)
                        os.environ[BACKEND.home_env_var] = str(self.codex_home)
                        if sys.stdin.isatty():
                            try:
                                fd = sys.stdin.fileno()
                                attrs = termios.tcgetattr(fd)
                                attrs[0] &= ~(termios.ICRNL | termios.INLCR | termios.IGNCR)
                                termios.tcsetattr(fd, termios.TCSANOW, attrs)
                            except (OSError, termios.error):
                                if DEBUG:
                                    traceback.print_exc()
                        os.environ[BACKEND.home_env_var] = str(self.codex_home)
                        _exec_agent(cwd=self.cwd, agent_args=self.codex_args)
                    except Exception:
                        traceback.print_exc()
                        os._exit(127)
        except Exception as e:
            self._stop_codex_app_server()
            _record_launch_attempt(
                _broker_launch_record(
                    stage="pty_fork",
                    error=f"pty setup failed before agent start: {type(e).__name__}: {e}",
                    cwd=self.cwd,
                    start_ts=start_ts,
                )
            )
            raise

        if local_terminal:
            try:
                fd = sys.stdin.fileno()
                self._stdin_termios = termios.tcgetattr(fd)
                tty.setraw(fd)
            except Exception:
                traceback.print_exc()
                self._stdin_termios = None

        try:
            _set_winsize(master_fd, rows, cols)
        except Exception:
            traceback.print_exc()

        st = State(
            codex_pid=pid,
            pty_master_fd=master_fd,
            cwd=self.cwd,
            start_ts=start_ts,
            codex_home=self.codex_home,
            sessions_dir=self.sessions_dir,
            busy=False,
            resume_session_id=self._resume_session_id,
            agent_backend=AGENT_BACKEND,
        )
        if AGENT_BACKEND == "cc":
            # Claude Code accepts its native /rename at the TUI editor; the
            # broker gates the write on readiness and idleness.
            st.session_name_control = True
        elif AGENT_BACKEND == "codex":
            st.session_name_control = bool(
                getattr(self, "_codex_app_server", None) is not None and self._codex_name_control
            )
        else:
            st.session_name_control = _read_pi_bridge_session_name_control(
                self.pi_active_session_marker_path,
                process_pid=pid,
            )
        st.slash_commands = (
            list(CODEX_LIVE_COMMANDS)
            if getattr(self, "_codex_app_server", None) is not None
            else default_slash_commands(AGENT_BACKEND)
        )
        declared_log_path = _session_log_path_from_args(args=self.codex_args, agent_backend=AGENT_BACKEND, sessions_dir=self.sessions_dir)
        st.declared_log_path = declared_log_path
        if AGENT_BACKEND in ("pi", "cc"):
            st.known_rollout_paths = set(prelaunch_rollout_paths)
        st.sock_path = SOCK_DIR / f"broker-{os.getpid()}.sock"
        # ``st.log_path`` denotes a session log that has actually been observed on
        # disk (i.e. bound). For Pi launches ``_ensure_pi_session_arg`` pre-declares
        # a future ``--session`` path that does not exist yet; keep that as
        # ``declared_log_path`` only and leave ``log_path`` unset until the log
        # watcher binds a real file. This matches ``session_discovery.py``, which
        # nulls a non-existent ``log_path``, and keeps the pre-log exit failure
        # guard honest: a web-owned agent that exits before its declared log
        # materializes must surface as ``agent_exit_before_log_bind`` rather than
        # silently disappearing.
        if declared_log_path is not None and declared_log_path.exists():
            st.log_path = declared_log_path
            try:
                st.log_off = int(declared_log_path.stat().st_size)
            except Exception:
                st.log_off = 0
        self.state = st
        if declared_log_path is not None and declared_log_path.exists():
            self._maybe_register_or_switch_rollout(log_path=declared_log_path)

        def _sigwinch(_signo: int, _frame: Any) -> None:
            try:
                r, c = _term_size()
                _set_winsize(master_fd, r, c)
            except Exception:
                traceback.print_exc()

        signal.signal(signal.SIGWINCH, _sigwinch)

        self._write_meta()
        threading.Thread(target=self._sock_server, daemon=True).start()
        threading.Thread(target=self._pty_to_stdout, daemon=True).start()
        if startup_pipe_read is not None:
            startup_fd = startup_pipe_read
            threading.Thread(target=lambda: self._startup_output_to_state(startup_fd), daemon=True).start()
        threading.Thread(target=self._shell_startup_watchdog, daemon=True).start()
        # Web-owned sessions launched inside tmux still have a real terminal and must
        # forward local pane input like a normal broker session.
        if local_terminal:
            threading.Thread(target=self._stdin_to_pty, daemon=True).start()
        threading.Thread(target=self._log_watcher, daemon=True).start()
        threading.Thread(target=self._discover_log_watcher, daemon=True).start()

        exit_code = 0
        try:
            while not self._stop.is_set():
                try:
                    wpid, status = os.waitpid(pid, os.WNOHANG)
                    if wpid == pid:
                        if os.WIFEXITED(status):
                            exit_code = int(os.WEXITSTATUS(status))
                        elif os.WIFSIGNALED(status):
                            exit_code = 128 + int(os.WTERMSIG(status))
                        break
                except ChildProcessError:
                    break
                time.sleep(0.1)
        finally:
            if self._stdin_termios is not None:
                try:
                    termios.tcsetattr(sys.stdin.fileno(), termios.TCSANOW, self._stdin_termios)
                except Exception:
                    traceback.print_exc()
                self._stdin_termios = None

        self._stop.set()
        try:
            os.close(master_fd)
        except Exception:
            traceback.print_exc()
        if pty_slave_fd is not None:
            try:
                os.close(pty_slave_fd)
            except Exception:
                traceback.print_exc()
        with self._lock:
            st2 = self.state
        # Defense-in-depth: treat a declared-but-missing log_path as unbound so a
        # pre-log agent exit is always recorded, even if some path assigned the
        # declared path without going through the watcher. ``log_path`` existing on
        # disk is the bound invariant shared with ``session_discovery.py``.
        if st2 and OWNER_TAG == "web" and not st2.prelog_failure_recorded:
            if st2.log_path is None or not st2.log_path.exists():
                _record_launch_attempt(
                    {
                        **_broker_launch_record(
                            stage="agent_exit_before_log_bind",
                            error=f"{AGENT_BIN} exited with status {exit_code} before a session log was bound",
                            cwd=st2.cwd,
                            start_ts=st2.start_ts,
                            agent_pid=st2.codex_pid,
                            log_path=st2.log_path,
                            exit_code=exit_code,
                        ),
                        "agent_exit_status": exit_code,
                        "broker_exit_status": exit_code,
                        "pty_tail": st2.output_tail[-4000:],
                    }
                )
            elif log_needs_post_log_bound_recovery(st2.log_path):
                base = _broker_launch_record(
                    stage="agent_exit_after_log_bind",
                    error=f"{AGENT_BIN} exited with status {exit_code} before completing the bound transcript turn",
                    cwd=st2.cwd,
                    start_ts=st2.start_ts,
                    agent_pid=st2.codex_pid,
                    log_path=st2.log_path,
                    exit_code=exit_code,
                )
                _record_launch_attempt(
                    compose_post_log_bound_failure_record(
                        session_id=st2.sock_path.stem if st2.sock_path else st2.session_id,
                        thread_id=st2.session_id,
                        launch_id=base.get("launch_id") if isinstance(base.get("launch_id"), str) else None,
                        stage="agent_exit_after_log_bind",
                        error=str(base.get("error")),
                        agent_backend=AGENT_BACKEND,
                        cwd=st2.cwd,
                        log_path=st2.log_path,
                        created_ts=st2.start_ts,
                        broker_pid=os.getpid(),
                        agent_pid=st2.codex_pid,
                        transport=base.get("transport") if isinstance(base.get("transport"), str) else None,
                        tmux_session=base.get("tmux_session") if isinstance(base.get("tmux_session"), str) else None,
                        tmux_window=base.get("tmux_window") if isinstance(base.get("tmux_window"), str) else None,
                        spawn_nonce=base.get("spawn_nonce") if isinstance(base.get("spawn_nonce"), str) else None,
                        model_provider=MODEL_PROVIDER_OVERRIDE,
                        preferred_auth_method=PREFERRED_AUTH_METHOD_OVERRIDE,
                        model=MODEL_OVERRIDE,
                        reasoning_effort=REASONING_EFFORT_OVERRIDE,
                        service_tier=SERVICE_TIER_OVERRIDE,
                        resume_session_id=base.get("resume_session_id") if isinstance(base.get("resume_session_id"), str) else None,
                        agent_exit_status=exit_code,
                        broker_exit_status=exit_code,
                        pty_tail=st2.output_tail[-4000:],
                    )
                )
        if st2:
            _unlink_clean_exit_evidence(st2.sock_path, exit_code)
        self._stop_codex_app_server()
        return exit_code


def main() -> None:
    _require_proc()
    ap = argparse.ArgumentParser(
        description="Foreground PTY broker for Codoxear CLI agents: preserves terminal UX and registers a control socket."
    )
    ap.add_argument("--cwd", default=os.getcwd(), help="Directory to run the agent in (default: current directory)")
    ap.add_argument("args", nargs=argparse.REMAINDER, help="Arguments after -- are passed to the selected agent CLI")
    ns = ap.parse_args()

    args = list(ns.args)
    if args and args[0] == "--":
        args = args[1:]
    if not args:
        args = []

    b = Broker(cwd=_expand_cwd(str(ns.cwd)), codex_args=args)
    raise SystemExit(b.run())


if __name__ == "__main__":
    main()
