from __future__ import annotations

"""Backend-neutral transcript events for subagent lifecycle/progress notices."""

from typing import Any


def _supported_backends() -> tuple[str, ...]:
    # Adapter modules import this module, so defer registry lookup until use.
    from .agent_backend import SUPPORTED_AGENT_BACKENDS, get_agent_backend

    return tuple(name for name in SUPPORTED_AGENT_BACKENDS
                 if get_agent_backend(name).capabilities.subagent_source != "none")


def emit_subagent_event(
    backend: str,
    *,
    event_id: str,
    text: str,
    ts: float | None = None,
) -> dict[str, Any]:
    """Build one normalized assistant commentary event for a backend subagent.

    Each backend supplies its native durable event identity.  The normalized
    prefix lets tail, history, search, and live delivery deduplicate the same
    event without a frontend/backend-specific rendering branch.
    """
    if backend not in _supported_backends():
        raise ValueError(f"unsupported subagent backend: {backend}")
    if not isinstance(event_id, str) or not event_id:
        raise ValueError("subagent event_id must be a non-empty string")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("subagent text must be non-empty")
    event: dict[str, Any] = {
        "role": "assistant",
        "text": text,
        "message_class": "commentary",
        "message_id": f"{backend}-subagent:{event_id}",
    }
    if ts is not None:
        event["ts"] = float(ts)
    return event


def is_subagent_event_id(value: Any) -> bool:
    return isinstance(value, str) and any(value.startswith(f"{backend}-subagent:") for backend in _supported_backends())
