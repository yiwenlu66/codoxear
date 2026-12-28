"""Pi's runtime model registry, read through one short-lived RPC probe.

Pi's model list is a runtime composition: builtin catalogs (auth-gated),
``models.json``, extension ``registerProvider`` and extension
``registerVirtualModel``. Only a running Pi can enumerate it, so this module
asks a ``pi --mode rpc`` process for ``get_available_models`` with extensions
loaded and keeps the answer against a filesystem fingerprint.

The probe is a full headless Pi startup: it executes every extension factory
the user has installed, not only the ones that register models. Measured on a
real configuration, one probe ran a self-update extension (lock file, and on
its own schedule a git fetch/rebase of the agent dir plus a Pi version
reconcile), announced intercom presence, connected to the tmux socket, ran
``npm root --global`` and took Pi's settings/auth/models-store/trust locks.
Callers include every broker's log-watcher thread (context windows), so a
successful snapshot is reused until the fingerprint changes and is never
re-probed on a timer: one probe per process per configuration state. Only a
failed probe is retried, after ``PI_REGISTRY_FAILURE_TTL_SECONDS``.

The deliberate gap: a registry change that no fingerprinted file reflects (the
contents of an installed git/npm package, credentials supplied through
environment variables, a Pi upgrade behind an unchanged launcher) is picked up
when the process restarts.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agent_backend import get_agent_backend

PI_REGISTRY_TIMEOUT_SECONDS = 15.0
PI_REGISTRY_FAILURE_TTL_SECONDS = 15.0
# How long a caller with no snapshot at all waits for the first probe. The probe
# is a full Pi startup (measured 0.75-9 s on a real configuration), so no request
# path may block on it: past this budget the caller gets the previous answer and
# the probe publishes whenever it finishes.
PI_REGISTRY_COLD_WAIT_SECONDS = 1.5
PI_REGISTRY_QUERY_ID = "codoxear-pi-registry"

PI_SUPPORTED_THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")

# Levels Pi offers only when the model's thinkingLevelMap names them.
_PI_OPT_IN_THINKING_LEVELS = frozenset({"xhigh", "max"})

# Directory names whose contents are not walked by the extensions listing; the
# directory entry itself (name + mtime) still participates in the fingerprint.
_EXTENSION_LISTING_PRUNED_DIRS = frozenset({"node_modules", ".git"})

# Broker-owned bridge identity. A probe started from inside a broker process
# inherits these, and a nested Pi must never act as that broker's Pi.
_BROKER_BRIDGE_ENV_VARS = ("CODEX_WEB_PI_ACTIVE_SESSION_FILE", "CODEX_WEB_PI_BRIDGE_PID")

PathSignature = tuple[str, bool, int | None, int | None]


@dataclass(frozen=True)
class PiRegistryModel:
    provider: str
    id: str
    name: str | None
    context_window: int | None
    reasoning: bool
    thinking_levels: tuple[str, ...]


@dataclass(frozen=True)
class _Snapshot:
    fingerprint: tuple
    agent_dir: str
    rows: tuple[PiRegistryModel, ...]
    # Monotonic time of the failed probe that left ``rows`` in place; ``None``
    # when ``rows`` is that fingerprint's own successful answer.
    failed_at: float | None


_CACHE: _Snapshot | None = None
_CACHE_LOCK = threading.Lock()

# Single-flight probe state: at most one probe process exists at a time, and it
# always runs off the caller's thread.
_PROBE_STATE_LOCK = threading.Lock()
_PROBE_KEY: tuple[str, tuple] | None = None
_PROBE_THREAD: threading.Thread | None = None
_PROBE_DONE: threading.Event | None = None

# Bumped on every publication so a cached projection built from an earlier
# snapshot (including the static one built while the first probe is still
# running) is re-read instead of outliving the snapshot it was built from.
_GENERATION = 0


def _now() -> float:
    return time.monotonic()


def _path_signature(path: Path) -> PathSignature:
    # Same shape as launch_defaults_runtime.path_signature (which imports this
    # module, so it cannot be imported here).
    try:
        stat_result = path.stat()
        return (str(path), True, int(stat_result.st_mtime_ns), int(stat_result.st_size))
    except (OSError, ValueError):
        return (str(path), False, None, None)


def _pi_executable() -> str | None:
    try:
        return shutil.which(get_agent_backend("pi").cli_bin())
    except Exception:
        return None


def _extensions_listing(root: Path) -> tuple[tuple[str, int, int], ...]:
    entries: list[tuple[str, int, int]] = []
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            for name in (*dirnames, *filenames):
                full = os.path.join(dirpath, name)
                try:
                    stat_result = os.stat(full)
                except OSError:
                    continue
                entries.append((os.path.relpath(full, root), int(stat_result.st_mtime_ns), int(stat_result.st_size)))
            dirnames[:] = [name for name in dirnames if name not in _EXTENSION_LISTING_PRUNED_DIRS]
    except Exception:
        return ()
    return tuple(sorted(entries))


def _shallow_listing(root: Path) -> tuple[tuple[str, int], ...]:
    entries: list[tuple[str, int]] = []
    try:
        with os.scandir(root) as it:
            for entry in it:
                try:
                    entries.append((entry.name, int(entry.stat().st_mtime_ns)))
                except OSError:
                    continue
    except Exception:
        return ()
    return tuple(sorted(entries))


def _executable_signature(executable: str | None) -> tuple:
    if not executable:
        return (("", False, None, None), ("", False, None, None))
    path = Path(executable)
    # A launcher wrapper (a shell script that execs the real CLI) keeps its own
    # stat across a Pi upgrade, so the resolved target is signed as well.
    resolved = Path(os.path.realpath(executable))
    return (_path_signature(path), _path_signature(resolved) if resolved != path else ("", False, None, None))


def pi_registry_fingerprint(*, models_path: Path, settings_path: Path) -> tuple:
    """Filesystem inputs of Pi's model registry; cheap, hashable, never raises.

    Covers what decides the registry from inside the agent dir: the Pi binary
    (plus the target it resolves to), models/settings/auth, the persisted
    plugin-discovery store (``models-store.json``), the provider-fallback
    extension's config, the self-update version pin, the extension sources, and
    the installed package set. Package or extension sources that settings.json
    references outside these locations are not observed.
    """
    agent_dir = models_path.parent
    return (
        _executable_signature(_pi_executable()),
        _path_signature(models_path),
        _path_signature(settings_path),
        _path_signature(agent_dir / "auth.json"),
        _path_signature(agent_dir / "models-store.json"),
        _path_signature(agent_dir / "provider-fallback.json"),
        _path_signature(agent_dir / "self-update.json"),
        _extensions_listing(agent_dir / "extensions"),
        _shallow_listing(agent_dir / "npm" / "node_modules"),
    )


def pi_registry_signature(*, models_path: Path, settings_path: Path) -> tuple:
    """Fingerprint plus a retry window while the registry is degraded.

    Two process-state terms ride on the fingerprint:

    * the publication generation, because the registry probe runs off-thread: a
      projection built while the first probe was still running (the static
      models.json one) must not outlive the snapshot that replaces it;
    * one bucket per failure retry window while the registry is degraded, so a
      static projection cached during a failure is rebuilt (and the probe
      retried) on that cadence instead of surviving until a file changes.
    """
    fingerprint = pi_registry_fingerprint(models_path=models_path, settings_path=settings_path)
    with _CACHE_LOCK:
        cache = _CACHE
        generation = _GENERATION
    signature: tuple = (*fingerprint, ("snapshot", generation))
    if cache is None or cache.failed_at is None or cache.agent_dir != str(models_path.parent):
        return signature
    return (*signature, ("degraded", int(_now() // PI_REGISTRY_FAILURE_TTL_SECONDS)))


def _thinking_levels(row: dict[str, Any]) -> tuple[str, ...]:
    # Mirrors getSupportedThinkingLevels in @earendil-works/pi-ai: a null map
    # entry removes a level, and xhigh/max exist only when the map names them.
    if not row.get("reasoning"):
        return ("off",)
    level_map = row.get("thinkingLevelMap")
    if not isinstance(level_map, dict):
        level_map = {}
    levels: list[str] = []
    for level in PI_SUPPORTED_THINKING_LEVELS:
        if level in level_map:
            if level_map[level] is None:
                continue
        elif level in _PI_OPT_IN_THINKING_LEVELS:
            continue
        levels.append(level)
    return tuple(levels)


def _registry_rows(raw_models: Any) -> tuple[PiRegistryModel, ...]:
    if not isinstance(raw_models, list):
        return ()
    seen: set[tuple[str, str]] = set()
    rows: list[PiRegistryModel] = []
    for row in raw_models:
        if not isinstance(row, dict):
            continue
        provider = row.get("provider")
        model_id = row.get("id")
        if not isinstance(provider, str) or not provider.strip():
            continue
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        key = (provider.strip(), model_id.strip())
        if key in seen:
            continue
        seen.add(key)
        name = row.get("name")
        context_window = row.get("contextWindow")
        rows.append(
            PiRegistryModel(
                provider=key[0],
                id=key[1],
                name=name.strip() if isinstance(name, str) and name.strip() else None,
                context_window=(
                    int(context_window)
                    if isinstance(context_window, int) and not isinstance(context_window, bool) and context_window > 0
                    else None
                ),
                reasoning=bool(row.get("reasoning")),
                thinking_levels=_thinking_levels(row),
            )
        )
    # Stable sort: providers by name, ids in the order the registry reported.
    return tuple(sorted(rows, key=lambda item: item.provider))


def _parse_probe_output(stdout: str) -> tuple[PiRegistryModel, ...] | None:
    for line in stdout.splitlines():
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("id") != PI_REGISTRY_QUERY_ID or obj.get("success") is not True:
            continue
        data = obj.get("data")
        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            return None
        return _registry_rows(data["models"])
    return None


def _run_probe(argv: list[str], *, env: dict[str, str], cwd: str, timeout: float) -> str | None:
    proc = subprocess.run(
        argv,
        input=json.dumps({"id": PI_REGISTRY_QUERY_ID, "type": "get_available_models"}) + "\n",
        text=True,
        capture_output=True,
        timeout=timeout,
        env=env,
        cwd=cwd,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 else None


def _probe_registry(*, agent_dir: Path) -> tuple[PiRegistryModel, ...] | None:
    """Rows from one probe, or ``None`` when the probe produced no answer."""
    executable = _pi_executable()
    if not executable:
        return None
    # Extensions must load (no --no-extensions): they are what registers the
    # virtual providers this probe exists to see.
    argv = [
        executable,
        "--mode",
        "rpc",
        "--no-session",
        "--no-tools",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--offline",
    ]
    # The codoxear external-session bridge is one of the extensions that load
    # here. Without its own external dir the probe would publish a phantom
    # external session row into the real app dir for as long as it lives.
    external_dir = tempfile.mkdtemp(prefix="codoxear-pi-registry-")
    try:
        env = {key: value for key, value in os.environ.items() if key not in _BROKER_BRIDGE_ENV_VARS}
        env["PI_OFFLINE"] = "1"
        # PI_CODING_AGENT_DIR is what Pi resolves its agent dir from; PI_HOME is
        # codoxear's own spelling of the same location.
        env["PI_CODING_AGENT_DIR"] = str(agent_dir)
        env["PI_HOME"] = str(agent_dir.parent)
        env["CODOXEAR_EXTERNAL_DIR"] = external_dir
        # cwd = agent dir keeps the probe to global settings: no project
        # resources and therefore no project-trust prompt.
        stdout = _run_probe(argv, env=env, cwd=str(agent_dir), timeout=PI_REGISTRY_TIMEOUT_SECONDS)
    except Exception:
        return None
    finally:
        shutil.rmtree(external_dir, ignore_errors=True)
    if not isinstance(stdout, str):
        return None
    try:
        return _parse_probe_output(stdout)
    except Exception:
        return None


def _publish(fingerprint: tuple, agent_dir: Path, rows: tuple[PiRegistryModel, ...] | None) -> None:
    global _CACHE, _GENERATION
    with _CACHE_LOCK:
        _GENERATION += 1
        previous_cache = _CACHE
        if rows is None:
            # The fingerprint moves for reasons that leave the registry alone (a
            # token refresh rewrites auth.json), so the previous answer for this
            # agent dir is the best one available.
            previous = (
                previous_cache.rows
                if previous_cache is not None and previous_cache.agent_dir == str(agent_dir)
                else ()
            )
            _CACHE = _Snapshot(fingerprint, str(agent_dir), previous, _now())
        else:
            _CACHE = _Snapshot(fingerprint, str(agent_dir), rows, None)


def _probe_worker(fingerprint: tuple, agent_dir: Path, done: threading.Event) -> None:
    try:
        _publish(fingerprint, agent_dir, _probe_registry(agent_dir=agent_dir))
    except Exception:
        _publish(fingerprint, agent_dir, None)
    finally:
        done.set()


def _start_probe(fingerprint: tuple, agent_dir: Path) -> threading.Event:
    """Start the probe for this agent dir and fingerprint unless it is running."""
    global _PROBE_KEY, _PROBE_THREAD, _PROBE_DONE
    key = (str(agent_dir), fingerprint)
    with _PROBE_STATE_LOCK:
        if (
            _PROBE_KEY == key
            and _PROBE_THREAD is not None
            and _PROBE_THREAD.is_alive()
            and _PROBE_DONE is not None
        ):
            return _PROBE_DONE
        done = threading.Event()
        thread = threading.Thread(
            target=_probe_worker,
            args=(fingerprint, agent_dir, done),
            name="codoxear-pi-registry",
            daemon=True,
        )
        _PROBE_KEY, _PROBE_THREAD, _PROBE_DONE = key, thread, done
        thread.start()
        return done


def pi_model_registry(
    *, models_path: Path, settings_path: Path, wait: bool = True
) -> tuple[PiRegistryModel, ...]:
    """Pi's available models, providers sorted by name, ids in registry order.

    Never raises and never blocks a caller that already has an answer. A
    successful snapshot is reused until the fingerprint changes; a probe is
    started off-thread whenever the snapshot is stale or absent. Only a cold
    caller (nothing published yet for this agent dir) waits, and only for
    ``PI_REGISTRY_COLD_WAIT_SECONDS``; ``wait=False`` never waits at all, which
    is what per-row context-window lookups use. A failed probe keeps serving the
    agent dir's last successful snapshot (else ``()``) and is retried after the
    failure TTL.
    """
    try:
        fingerprint = pi_registry_fingerprint(models_path=models_path, settings_path=settings_path)
        agent_dir = models_path.parent
        agent_dir_key = str(agent_dir)
        with _CACHE_LOCK:
            cache = _CACHE
        if cache is not None and cache.fingerprint == fingerprint:
            if cache.failed_at is None or _now() - cache.failed_at <= PI_REGISTRY_FAILURE_TTL_SECONDS:
                return cache.rows
        done = _start_probe(fingerprint, agent_dir)
        if cache is not None and cache.agent_dir == agent_dir_key:
            # Stale but usable: serve it and let the probe land on a later call.
            return cache.rows
        if not wait:
            return ()
        done.wait(PI_REGISTRY_COLD_WAIT_SECONDS)
        with _CACHE_LOCK:
            published = _CACHE
        if published is not None and published.agent_dir == agent_dir_key:
            return published.rows
        return ()
    except Exception:
        return ()


def pi_context_windows(*, models_path: Path, settings_path: Path) -> dict[tuple[str, str], int]:
    # Per-row lookups run in broker log-watcher threads: never wait for a probe.
    return {
        (row.provider, row.id): row.context_window
        for row in pi_model_registry(models_path=models_path, settings_path=settings_path, wait=False)
        if row.context_window is not None
    }
