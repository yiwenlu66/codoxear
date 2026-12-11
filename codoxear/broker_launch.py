from __future__ import annotations

import functools
import json
import os
import pwd
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from codoxear.agent_backend import get_agent_backend, normalize_agent_backend
from codoxear.util import default_app_dir as _default_app_dir
from codoxear.util import read_session_meta_payload as _read_session_meta_payload


SHELL_PRE_EXEC_MARKER = "\x1b]777;codoxear=agent-exec-start\x07"
SHELL_PRE_EXEC_MARKER_BYTES = SHELL_PRE_EXEC_MARKER.encode("utf-8")


def _resume_session_id_from_args(args: list[str], *, agent_backend: str) -> str | None:
    backend = normalize_agent_backend(agent_backend)
    resume_style = get_agent_backend(backend).capabilities.resume_style
    if resume_style == "session_flag":
        for idx, token in enumerate(args):
            if token != "--session":
                continue
            if (idx + 1) >= len(args):
                return None
            resume_id = str(args[idx + 1] or "").strip()
            if not resume_id:
                return None
            if resume_id.endswith(".jsonl"):
                try:
                    payload = _read_session_meta_payload(Path(resume_id), agent_backend="pi", timeout_s=0.0)
                except Exception:
                    return None
                if isinstance(payload, dict):
                    sid = payload.get("id")
                    if isinstance(sid, str) and sid:
                        return sid
                return None
            return resume_id
        return None
    if resume_style not in ("resume_flag", "subcommand"):
        return None
    for idx, token in enumerate(args):
        expected = "--resume" if resume_style == "resume_flag" else "resume"
        if token != expected:
            continue
        if (idx + 1) >= len(args):
            return None
        resume_id = str(args[idx + 1] or "").strip()
        return resume_id or None
    return None


def _session_log_path_from_args(*, args: list[str], agent_backend: str, sessions_dir: Path) -> Path | None:
    if get_agent_backend(agent_backend).capabilities.resume_style != "session_flag":
        return None
    for idx, token in enumerate(args):
        if token != "--session":
            continue
        if (idx + 1) >= len(args):
            return None
        raw = str(args[idx + 1] or "").strip()
        if (not raw) or (not raw.endswith(".jsonl")):
            return None
        path = Path(raw).expanduser()
        try:
            resolved = path.resolve()
        except Exception:
            resolved = path
        try:
            resolved.relative_to(sessions_dir.resolve())
        except Exception:
            return None
        return resolved
    return None


def _pi_session_dir_name(cwd: str) -> str:
    normalized = cwd.lstrip("/\\").replace("/", "-").replace("\\", "-").replace(":", "-")
    return f"--{normalized}--"


def _pi_session_dir_from_args(*, args: list[str], cwd: str, sessions_dir: Path) -> Path | None:
    for idx, token in enumerate(args):
        if token == "--no-session":
            return None
        if token != "--session-dir":
            continue
        if (idx + 1) >= len(args):
            return None
        raw = str(args[idx + 1] or "").strip()
        if not raw:
            return None
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = (Path(cwd) / path).resolve()
        return path
    return sessions_dir / _pi_session_dir_name(cwd)


def _pi_new_session_log_path(*, cwd: str, sessions_dir: Path) -> Path:
    session_dir = sessions_dir / _pi_session_dir_name(cwd)
    session_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    filename = f"{timestamp.replace(':', '-').replace('.', '-')}_{uuid.uuid4()}.jsonl"
    return session_dir / filename


def _pi_active_session_marker_path(*, broker_pid: int | None = None) -> Path:
    pid = int(os.getpid() if broker_pid is None else broker_pid)
    return _default_app_dir() / "pi-active-sessions" / f"broker-{pid}.json"


def _pi_bridge_extension_path() -> Path:
    return Path(__file__).resolve().parent / "pi_active_session_bridge.ts"


def _ensure_pi_bridge_args(*, args: list[str], marker_path: Path, agent_backend: str) -> list[str]:
    if not get_agent_backend(agent_backend).capabilities.uses_pi_bridge_extension:
        return list(args)
    bridge = str(_pi_bridge_extension_path())
    out = list(args)
    for idx, token in enumerate(out[:-1]):
        if token in ("--extension", "-e") and out[idx + 1] == bridge:
            os.environ["CODEX_WEB_PI_ACTIVE_SESSION_FILE"] = str(marker_path)
            return out
    os.environ["CODEX_WEB_PI_ACTIVE_SESSION_FILE"] = str(marker_path)
    out.extend(["--extension", bridge])
    return out


PI_APPROVE_CACHE_FILENAME = "pi-approve-capability.json"


def _pi_approve_cache_dir() -> Path:
    """Where the verdict lives. A seam so tests never write the live app dir."""
    return _default_app_dir()


def _pi_approve_cache_path() -> Path:
    return _pi_approve_cache_dir() / PI_APPROVE_CACHE_FILENAME


def _agent_bin_identity(agent_bin: str) -> dict[str, Any] | None:
    """Identify the installed binary a verdict belongs to.

    The capability is a property of the binary, not of the process, so the
    verdict is reusable until that binary is replaced. Realpath + size +
    mtime_ns is the identity ccache-style tooling uses for the same question; a
    replaced binary changes at least one of them.
    """
    raw = str(agent_bin or "").strip()
    if not raw:
        return None
    try:
        resolved = shutil.which(raw) or raw
        target = os.path.realpath(resolved)
        st = os.stat(target)
    except OSError:
        return None
    return {"bin": target, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def _read_pi_approve_capability(identity: Mapping[str, Any]) -> bool | None:
    try:
        payload = json.loads(_pi_approve_cache_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    entry = payload.get("verdicts")
    if not isinstance(entry, dict):
        return None
    record = entry.get(str(identity.get("bin")))
    if not isinstance(record, dict):
        return None
    if record.get("size") != identity.get("size") or record.get("mtime_ns") != identity.get("mtime_ns"):
        return None
    supported = record.get("approve")
    return supported if isinstance(supported, bool) else None


def _write_pi_approve_capability(identity: Mapping[str, Any], supported: bool) -> None:
    """Persist one verdict. A failed write only costs the next probe."""
    path = _pi_approve_cache_path()
    verdicts: dict[str, Any] = {}
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(existing, dict) and isinstance(existing.get("verdicts"), dict):
            verdicts = dict(existing["verdicts"])
    except (OSError, ValueError):
        verdicts = {}
    verdicts[str(identity.get("bin"))] = {
        "size": identity.get("size"),
        "mtime_ns": identity.get("mtime_ns"),
        "approve": bool(supported),
        "ts": datetime.now(timezone.utc).timestamp(),
    }
    tmp_name = ""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent), delete=False) as handle:
            tmp_name = handle.name
            json.dump({"version": 1, "verdicts": verdicts}, handle, sort_keys=True)
        os.replace(tmp_name, path)
        tmp_name = ""
    except OSError:
        pass
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _probe_pi_approve(agent_bin: str) -> bool:
    try:
        result = subprocess.run([agent_bin, "--help"], capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"error: could not probe {agent_bin} --help for --approve support: {exc}", file=sys.stderr)
        return False
    return "--approve" in (result.stdout + result.stderr)


@functools.lru_cache(maxsize=None)
def _approve_supported_for_identity(agent_bin: str, size: int, mtime_ns: int) -> bool:
    identity = {"bin": agent_bin, "size": size, "mtime_ns": mtime_ns}
    cached = _read_pi_approve_capability(identity)
    if cached is not None:
        return cached
    supported = _probe_pi_approve(agent_bin)
    _write_pi_approve_capability(identity, supported)
    return supported


def _pi_supports_approve(agent_bin: str) -> bool:
    """Whether this Pi build accepts ``--approve``.

    Pi builds that predate project trust treat ``--approve`` as an unknown option
    and exit(1) at startup, so the flag may only be passed to a build that lists
    it in ``--help``. ``pi --help`` boots the whole Pi module graph (~1 s), and
    every launch is a fresh broker process, so the verdict is cached by binary
    identity in the app dir instead of being re-probed per session. A failed
    probe withholds the flag (Pi then behaves as it did before) and says so on
    stderr and is not cached. Both caches are keyed by identity, so replacing
    the binary invalidates the verdict in a long-lived process too.
    """
    identity = _agent_bin_identity(agent_bin)
    if identity is None:
        return _probe_pi_approve(agent_bin)
    return _approve_supported_for_identity(
        str(identity["bin"]),
        int(identity["size"]),
        int(identity["mtime_ns"]),
    )


def clear_pi_approve_caches(*, remove_file: bool = True) -> None:
    """Drop both the in-process and on-disk verdicts (tests, diagnostics)."""
    _approve_supported_for_identity.cache_clear()
    if not remove_file:
        return
    try:
        _pi_approve_cache_path().unlink()
    except OSError:
        pass


def warm_pi_approve_capability(agent_bin: str | None = None) -> bool | None:
    """Resolve the ``--approve`` verdict once, off any request path.

    Called from the server bootstrap so the first web launch after an upgrade
    does not pay the probe; returns the verdict, or ``None`` when Pi is absent.
    """
    raw = (agent_bin or os.environ.get("CODEX_WEB_PI_BIN") or shutil.which("pi") or "").strip()
    identity = _agent_bin_identity(raw)
    if identity is None:
        return None
    return _pi_supports_approve(str(identity["bin"]))

def _ensure_pi_approve_args(*, args: list[str], agent_backend: str, agent_bin: str) -> list[str]:
    """Trust project-local Pi resources for this run, so Pi never opens its trust dialog.

    Codoxear sessions cannot see or answer that modal, and it swallows injected
    sends. ``--approve`` is appended last: Pi would read a following bare token
    as the value of a flag it does not know.
    """
    out = list(args)
    if not get_agent_backend(agent_backend).capabilities.approve_project_resources:
        return out
    if not _pi_supports_approve(agent_bin):
        return out
    out.append("--approve")
    return out


def _pi_active_session_caps_path(marker_path: Path) -> Path:
    return Path(f"{marker_path}.caps")


def _pi_bridge_socket_path(marker_path: Path) -> Path:
    return Path(f"{marker_path}.bridge.sock")


def _reset_pi_active_session_marker(marker_path: Path) -> None:
    for path in (
        marker_path,
        _pi_active_session_caps_path(marker_path),
        Path(f"{marker_path}.receipt"),
        _pi_bridge_socket_path(marker_path),
    ):
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        except Exception:
            continue


def _read_pi_prompt_receipt(marker_path: Path, *, process_pid: int) -> tuple[str, int] | None:
    """Read agent-loop ingestion evidence from this Pi process, independent of its log."""
    if type(process_pid) is not int or process_pid <= 0:
        return None
    try:
        data = json.loads(Path(f"{marker_path}.receipt").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        return None
    if type(data.get("pid")) is not int or data["pid"] != process_pid:
        return None
    digest = data.get("textSha256")
    timestamp = data.get("messageTimestamp")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        return None
    if type(timestamp) is not int or not 0 < timestamp <= 2**53 - 1:
        return None
    return digest, timestamp


def _read_pi_active_session_run_settings(marker_path: Path, *, process_pid: int) -> dict[str, str] | None:
    """Read live model/effort from the bridge caps file, when written by the current Pi process.

    The live source (the bridge inside Pi) knows the current settings directly,
    so a running session never needs a log replay to learn its own model/effort.
    """
    if not isinstance(process_pid, int) or process_pid <= 0:
        return None
    try:
        data = json.loads(_pi_active_session_caps_path(marker_path).read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("bridgeVersion", 0) < 2 or data.get("pid") != process_pid:
        return None
    out: dict[str, str] = {}
    for key, target in (("model_provider", "model_provider"), ("model", "model"), ("reasoning_effort", "reasoning_effort")):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            out[target] = value.strip()
    return out or None


def _read_pi_active_session_marker(marker_path: Path, *, sessions_dir: Path) -> Path | None:
    try:
        data = json.loads(marker_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("version") != 1:
        return None
    raw = data.get("sessionFile")
    if not isinstance(raw, str) or not raw.strip() or not raw.endswith(".jsonl"):
        return None
    path = Path(raw).expanduser()
    try:
        resolved = path.resolve()
    except Exception:
        resolved = path
    try:
        resolved.relative_to(sessions_dir.resolve())
    except Exception:
        return None
    return resolved


def _pi_bridge_session_is_live(marker_path: Path, *, sessions_dir: Path, process_pid: int) -> bool:
    """Return whether this Pi process has published its live session marker.

    The bridge writes the marker from ``session_start``, which Pi emits after
    its interactive UI has started and is therefore already reading stdin. A
    marker written by another process, or one that names no session file under
    the sessions directory, proves nothing about this process.
    """
    if not isinstance(process_pid, int) or process_pid <= 0:
        return False
    try:
        data = json.loads(marker_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(data, dict) or data.get("version") != 1:
        return False
    if data.get("pid") != process_pid:
        return False
    raw = data.get("sessionFile")
    if not isinstance(raw, str) or not raw.strip() or not raw.endswith(".jsonl"):
        return False
    path = Path(raw).expanduser()
    try:
        resolved = path.resolve()
    except Exception:
        resolved = path
    try:
        resolved.relative_to(sessions_dir.resolve())
    except Exception:
        return False
    return True


def _read_pi_active_session_commands(
    marker_path: Path,
    *,
    sessions_dir: Path,
    process_pid: int,
) -> list[dict[str, str]] | None:
    """Read full command registry from a current bridge caps file."""
    if not isinstance(process_pid, int) or process_pid <= 0:
        return None
    try:
        data = json.loads(_pi_active_session_caps_path(marker_path).read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("bridgeVersion", 0) < 2 or data.get("pid") != process_pid:
        return None
    commands = data.get("commands")
    if not isinstance(commands, list):
        return None
    return [item for item in commands if isinstance(item, dict) and isinstance(item.get("name"), str)]


def _read_pi_active_session_marker_capability(
    marker_path: Path,
    *,
    sessions_dir: Path,
    process_pid: int,
) -> bool:
    """Return the Pi thinking capability advertised by the live bridge process.

    A session marker proves the feature only when it is valid for this Pi
    session and was written by the current Pi process. A companion caps file
    lets an extension reload advertise the feature without a session event.
    Parsing remains fail-closed: malformed, stale, and foreign files do not
    enable the picker.
    """
    if not isinstance(process_pid, int) or process_pid <= 0:
        return False

    def read_json(path: Path) -> dict[str, object] | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    def has_current_bridge(data: dict[str, object]) -> bool:
        return (
            isinstance(data.get("bridgeVersion"), int)
            and not isinstance(data.get("bridgeVersion"), bool)
            and data["bridgeVersion"] >= 2
            and data.get("pid") == process_pid
        )

    marker = read_json(marker_path)
    if marker is not None and marker.get("version") == 1 and has_current_bridge(marker):
        raw = marker.get("sessionFile")
        if isinstance(raw, str) and raw.strip() and raw.endswith(".jsonl"):
            path = Path(raw).expanduser()
            try:
                resolved = path.resolve()
            except Exception:
                resolved = path
            try:
                resolved.relative_to(sessions_dir.resolve())
            except Exception:
                pass
            else:
                return True

    caps = read_json(_pi_active_session_caps_path(marker_path))
    if caps is None or not has_current_bridge(caps):
        return False
    features = caps.get("features")
    return isinstance(features, list) and "thinking" in features


def _read_pi_bridge_features(
    marker_path: Path,
    *,
    process_pid: int,
) -> frozenset[str]:
    """The capability strings a *live* bridge advertises for this Pi process.

    The caps file is rewritten at every extension load (including ``/reload``),
    so it is the one place a running bridge can advertise a new control without
    a session event. Fail-closed: a missing, malformed, foreign, or older caps
    file advertises nothing.
    """
    if not isinstance(process_pid, int) or process_pid <= 0:
        return frozenset()
    try:
        data = json.loads(_pi_active_session_caps_path(marker_path).read_text(encoding="utf-8"))
    except Exception:
        return frozenset()
    if not isinstance(data, dict):
        return frozenset()
    version = data.get("bridgeVersion")
    if not isinstance(version, int) or isinstance(version, bool) or version < 2:
        return frozenset()
    if data.get("pid") != process_pid:
        return frozenset()
    features = data.get("features")
    if not isinstance(features, list):
        return frozenset()
    return frozenset(item for item in features if isinstance(item, str))


def _read_pi_bridge_session_name_control(
    marker_path: Path,
    *,
    process_pid: int,
) -> bool:
    """Whether the live bridge can rename the Pi session in-process."""
    return "session-name" in _read_pi_bridge_features(marker_path, process_pid=process_pid)


def _read_pi_active_session_marker_state(
    marker_path: Path,
    *,
    sessions_dir: Path,
    process_pid: int,
) -> dict[str, object]:
    """Return a diagnostic-only projection of the live Pi bridge files.

    This reader deliberately reports invalid and foreign writers instead of
    treating them as absent: discovery still fails closed, while diagnostics
    can show why a bridge was not accepted. No arbitrary marker payload is
    exposed; session files remain subject to the same sessions-dir boundary as
    log discovery.
    """
    caps_path = _pi_active_session_caps_path(marker_path)

    def read_json(path: Path) -> tuple[bool, dict[str, object] | None]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return False, None
        except Exception:
            return True, None
        return True, data if isinstance(data, dict) else None

    def bridge_valid(data: dict[str, object] | None) -> bool:
        return bool(
            data is not None
            and isinstance(data.get("bridgeVersion"), int)
            and not isinstance(data.get("bridgeVersion"), bool)
            and data["bridgeVersion"] >= 2
        )

    def current_process(data: dict[str, object] | None) -> bool:
        return bool(bridge_valid(data) and isinstance(process_pid, int) and process_pid > 0 and data.get("pid") == process_pid)

    marker_present, marker_data = read_json(marker_path)
    caps_present, caps_data = read_json(caps_path)
    marker_file = None
    marker_file_valid = False
    if marker_data is not None and marker_data.get("version") == 1:
        raw = marker_data.get("sessionFile")
        if isinstance(raw, str) and raw.strip() and raw.endswith(".jsonl"):
            candidate = Path(raw).expanduser()
            try:
                resolved = candidate.resolve()
            except Exception:
                resolved = candidate
            try:
                resolved.relative_to(sessions_dir.resolve())
            except Exception:
                pass
            else:
                marker_file = str(resolved)
                marker_file_valid = True

    def string_value(data: dict[str, object] | None, key: str) -> str | None:
        value = data.get(key) if data is not None else None
        return value if isinstance(value, str) and value else None

    def pid_value(data: dict[str, object] | None) -> int | None:
        value = data.get("pid") if data is not None else None
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None

    features = caps_data.get("features") if caps_data is not None else None
    feature_names = [item for item in features if isinstance(item, str)] if isinstance(features, list) else []
    commands = caps_data.get("commands") if caps_data is not None else None
    command_names = [item["name"] for item in commands if isinstance(item, dict) and isinstance(item.get("name"), str)] if isinstance(commands, list) else []
    thinking_capable = current_process(caps_data) and "thinking" in feature_names
    commands_registered = isinstance(commands, list)
    marker_current = current_process(marker_data)

    return {
        "marker_path": str(marker_path),
        "caps_path": str(caps_path),
        "expected_process_pid": process_pid if isinstance(process_pid, int) and process_pid > 0 else None,
        "marker": {
            "present": marker_present,
            "parse_valid": marker_data is not None and marker_data.get("version") == 1 and bridge_valid(marker_data),
            "current_process": marker_current,
            "session_file_valid": marker_file_valid,
            "active": marker_current and marker_file_valid,
            "pid": pid_value(marker_data),
            "session_file": marker_file,
            "session_id": string_value(marker_data, "sessionId"),
            "reason": string_value(marker_data, "reason"),
            "updated_at": string_value(marker_data, "updatedAt"),
        },
        "caps": {
            "present": caps_present,
            "parse_valid": bridge_valid(caps_data),
            "current_process": current_process(caps_data),
            "pid": pid_value(caps_data),
            "features": feature_names,
            "thinking_capable": thinking_capable,
            "commands_registered": commands_registered,
            "command_names": command_names,
            "updated_at": string_value(caps_data, "updatedAt"),
        },
        "commands_without_thinking_capability": commands_registered and not thinking_capable,
    }


class PiActiveSessionMarkerObserver:
    """Emits one diagnostic message for each meaningful bridge-state transition."""

    def __init__(self) -> None:
        self._previous: dict[str, object] | None = None

    def observe(self, state: dict[str, object]) -> list[str]:
        previous = self._previous
        self._previous = state
        if previous is None:
            return []
        previous_marker = previous.get("marker") if isinstance(previous.get("marker"), dict) else {}
        marker = state.get("marker") if isinstance(state.get("marker"), dict) else {}
        caps = state.get("caps") if isinstance(state.get("caps"), dict) else {}
        messages: list[str] = []
        previous_pid = previous_marker.get("pid")
        pid = marker.get("pid")
        if isinstance(previous_pid, int) and isinstance(pid, int) and previous_pid != pid:
            messages.append(f"Pi bridge marker handover: writer pid changed {previous_pid} -> {pid}")
        if previous_marker.get("present") is True and marker.get("present") is False:
            messages.append("Pi bridge marker went stale: marker file was deleted")
        if (
            previous.get("commands_without_thinking_capability") is not True
            and state.get("commands_without_thinking_capability") is True
        ):
            command_count = len(caps.get("command_names", [])) if isinstance(caps.get("command_names"), list) else 0
            messages.append(f"Pi bridge caps anomaly: command registry ({command_count} commands) has no current thinking capability")
        return messages


def _ensure_pi_session_arg(*, args: list[str], cwd: str, sessions_dir: Path, agent_backend: str) -> list[str]:
    if not get_agent_backend(agent_backend).capabilities.preallocate_session_path:
        return list(args)
    out = list(args)
    session_dir = _pi_session_dir_from_args(args=out, cwd=cwd, sessions_dir=sessions_dir)
    if session_dir is None:
        return out
    for token in out:
        if token == "--session":
            return out
    if session_dir == sessions_dir / _pi_session_dir_name(cwd):
        log_path = _pi_new_session_log_path(cwd=cwd, sessions_dir=sessions_dir)
    else:
        session_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        filename = f"{timestamp.replace(':', '-').replace('.', '-')}_{uuid.uuid4()}.jsonl"
        log_path = session_dir / filename
    out.extend(["--session", str(log_path)])
    return out


def _expand_cwd(cwd: str) -> str:
    if not isinstance(cwd, str) or not cwd.strip():
        raise ValueError("cwd must be a non-empty string")
    home = str(Path.home())
    s = cwd.strip().replace("${HOME}", home)
    s = re.sub(r"\$HOME(?![A-Za-z0-9_])", home, s)
    return os.path.abspath(os.path.expanduser(os.path.expandvars(s)))


def _user_shell() -> str:
    sh = os.environ.get("SHELL")
    if isinstance(sh, str) and sh.strip():
        return sh.strip()
    try:
        return pwd.getpwuid(os.getuid()).pw_shell
    except Exception:
        return "/bin/zsh"


def _shell_argv_for_command(cmd: str, *, user_shell: Callable[[], str] = _user_shell) -> list[str]:
    shell = user_shell()
    # -l: login (read profile); -i: interactive (read rc); -c: run command; command begins with exec to avoid wrapper processes.
    return [shell, "-l", "-i", "-c", cmd]


def _augmented_exec_path(raw_path: str | None) -> str:
    """Return a PATH that can find common user-installed CLI locations.

    Web-owned brokers do not inherit an interactive shell's PATH.  Keeping the
    original entries first preserves explicit deployment configuration, while
    the appended locations cover standard macOS/Linux package installs.
    """
    parts: list[str] = []
    seen: set[str] = set()

    def add(path: str) -> None:
        cleaned = str(path or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            parts.append(cleaned)

    for item in str(raw_path or "").split(os.pathsep):
        add(item)
    for item in (
        "/opt/homebrew/bin",
        "/opt/homebrew/sbin",
        "/usr/local/bin",
        "/usr/local/sbin",
        str(Path.home() / ".local" / "bin"),
        str(Path.home() / ".cargo" / "bin"),
    ):
        add(item)
    return os.pathsep.join(parts)


def _agent_exec_argv_and_env(*, agent_bin: str, agent_args: list[str]) -> tuple[list[str], dict[str, str]]:
    """Build a resolvable CLI argv without relying on a shell profile."""
    env = dict(os.environ)
    if env.get("CODEX_WEB_PI_ACTIVE_SESSION_FILE"):
        # Executed in the PTY child immediately before exec, not in the broker.
        # A nested plain Pi inherits this stamp but must not own this marker.
        env["CODEX_WEB_PI_BRIDGE_PID"] = str(os.getpid())
    env["PATH"] = _augmented_exec_path(env.get("PATH"))
    executable = agent_bin
    if os.sep not in executable and not os.path.isabs(executable):
        resolved = shutil.which(executable, path=env["PATH"])
        if resolved:
            executable = resolved
    return [executable, *agent_args], env


def _attach_pty_slave(pty_slave_path: str) -> None:
    """Make a pre-opened PTY slave this process's terminal before exec."""
    fd = os.open(pty_slave_path, os.O_RDWR)
    try:
        for target in (0, 1, 2):
            os.dup2(fd, target)
    finally:
        if fd > 2:
            os.close(fd)


def _agent_shell_command(argv: list[str], *, pty_slave_path: str) -> str:
    q = shlex.quote
    script = (
        "import os, sys\n"
        "fd = os.open(sys.argv[1], os.O_RDWR)\n"
        "try:\n"
        "    for target in (0, 1, 2):\n"
        "        os.dup2(fd, target)\n"
        "finally:\n"
        "    if fd > 2:\n"
        "        os.close(fd)\n"
        "os.write(1, sys.argv[2].encode('utf-8'))\n"
        "argv = sys.argv[3:]\n"
        "os.execvpe(argv[0], argv, os.environ)\n"
    )
    trampoline = [sys.executable, "-c", script, pty_slave_path, SHELL_PRE_EXEC_MARKER, *argv]
    return "exec " + " ".join(q(x) for x in trampoline)
