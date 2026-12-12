"""On-demand OAR model discovery, isolated from session-list launch defaults."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any

from .agent_backend.oar import OAR_SUPPORTED_RUNTIMES


BRIDGE = Path(__file__).resolve().parent / "oar_bridge" / "oar-bridge.mjs"
CACHE_TTL_S = 60.0


@dataclass
class _Flight:
    done: threading.Event = field(default_factory=threading.Event)
    result: dict[str, Any] | None = None


_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_INFLIGHT: dict[tuple[str, str], _Flight] = {}
_LOCK = threading.Lock()


def _error(runtime: str, detail: str, *, kind: str = "error") -> dict[str, Any]:
    return {"runtime": runtime, "kind": kind, "detail": detail, "models": []}


def _query_bridge(runtime: str, cwd: str, timeout_s: float) -> dict[str, Any]:
    if not (BRIDGE.parent / "node_modules" / "@botiverse" / "oar").is_dir():
        return _error(runtime, "OAR dependencies missing", kind="unavailable")
    command: dict[str, Any] = {"t": "list_models", "runtime": runtime}
    if cwd:
        command["cwd"] = cwd
    env = os.environ.copy()
    env["PATH"] = str(Path.home() / ".local" / "bin") + os.pathsep + env.get("PATH", "")
    try:
        completed = subprocess.run(
            ["node", str(BRIDGE)],
            input=json.dumps(command, ensure_ascii=False) + "\n",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            cwd=str(BRIDGE.parent),
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _error(runtime, "OAR model listing timed out")
    except OSError as exc:
        return _error(runtime, f"OAR model listing could not start: {exc.strerror or exc}")

    protocol_error = ""
    for line in completed.stdout.splitlines():
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(message, dict):
            continue
        if message.get("t") == "models" and message.get("runtime") == runtime:
            return message
        if message.get("t") in {"error", "open_failed"} and not protocol_error:
            raw = message.get("message")
            protocol_error = raw.strip() if isinstance(raw, str) else ""
    if protocol_error:
        return _error(runtime, protocol_error)
    if completed.returncode:
        return _error(runtime, f"OAR model bridge exited with code {completed.returncode}")
    return _error(runtime, "OAR model bridge returned no model list")


def _string(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _effort_levels(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    levels: list[str] = []
    for entry in value:
        level = _string(entry)
        if level is not None and level not in levels:
            levels.append(level)
    return levels


def _normalize_model(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    model_id = _string(entry.get("id"))
    if model_id is None:
        return None
    provider = entry.get("provider")
    provider_name = None
    if isinstance(provider, dict):
        provider_name = _string(provider.get("displayName")) or _string(provider.get("id"))
    elif isinstance(provider, str):
        provider_name = _string(provider)
    return {
        "id": model_id,
        "display_name": _string(entry.get("displayName")) or model_id,
        "default": entry.get("default") is True,
        "effort_levels": _effort_levels(entry.get("effortLevels")),
        "default_effort": _string(entry.get("defaultEffort")),
        "disabled_reason": _string(entry.get("disabledReason")),
        "provider": provider_name,
    }


def _normalize_ok(runtime: str, message: dict[str, Any]) -> dict[str, Any]:
    raw_models = message.get("models")
    models = [model for entry in raw_models if (model := _normalize_model(entry)) is not None] if isinstance(raw_models, list) else []
    default = next((model for model in models if model["default"]), None)
    union: list[str] = []
    for model in models:
        for level in model["effort_levels"]:
            if level not in union:
                union.append(level)
    return {
        "runtime": runtime,
        "kind": "ok",
        "models": models,
        "default_model": default["id"] if default else None,
        "default_effort": default["default_effort"] if default else None,
        # Antigravity reports levels only on its default model. Prefer that
        # authoritative set; runtimes without it still expose their union.
        "effort_levels": list(default["effort_levels"]) if default and default["effort_levels"] else union,
    }


def list_oar_models(runtime: str, *, cwd: str | None = None, refresh: bool = False, timeout_s: float = 20.0) -> dict[str, Any]:
    """List one runtime's models without ever probing from the session catalog.

    Only successful lists are cached. A concurrent caller joins the same flight
    even for a failed lookup, so a burst cannot spawn duplicate Node/CLI trees;
    the next later request is free to retry after a login or installation.
    """
    if runtime not in OAR_SUPPORTED_RUNTIMES:
        raise ValueError(f"unsupported OAR runtime: {runtime}")
    resolved_cwd = str(Path(cwd).expanduser().resolve()) if isinstance(cwd, str) and cwd.strip() else ""
    key = (runtime, resolved_cwd)
    now = time.monotonic()
    with _LOCK:
        cached = _CACHE.get(key)
        if not refresh and cached is not None and now - cached[0] < CACHE_TTL_S:
            return copy.deepcopy(cached[1])
        flight = _INFLIGHT.get(key)
        owner = flight is None
        if owner:
            flight = _Flight()
            _INFLIGHT[key] = flight
    assert flight is not None
    if not owner:
        if not flight.done.wait(max(0.001, float(timeout_s))):
            return _error(runtime, "OAR model listing timed out")
        if flight.result is None:
            return _error(runtime, "OAR model listing failed")
        return copy.deepcopy(flight.result)

    result: dict[str, Any]
    try:
        message = _query_bridge(runtime, resolved_cwd, float(timeout_s))
        if message.get("kind") == "ok":
            result = _normalize_ok(runtime, message)
        else:
            kind = message.get("kind")
            result = {
                "runtime": runtime,
                "kind": kind if isinstance(kind, str) and kind else "error",
                "models": [],
            }
            for field_name in ("detail", "reason"):
                value = _string(message.get(field_name))
                if value is not None:
                    result[field_name] = value
    except Exception as exc:
        # Discovery is an optional control surface: transport/protocol failures
        # are data for the dialog, never a session-list or route failure.
        result = _error(runtime, str(exc) or exc.__class__.__name__)
    with _LOCK:
        if result.get("kind") == "ok":
            _CACHE[key] = (time.monotonic(), copy.deepcopy(result))
        flight.result = result
        if _INFLIGHT.get(key) is flight:
            del _INFLIGHT[key]
        flight.done.set()
    return copy.deepcopy(result)
