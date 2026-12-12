from __future__ import annotations

from typing import Any

from .agent_backend import get_agent_backend, SUPPORTED_AGENT_BACKENDS
from .pi_log import pi_assistant_error_text
from .pi_log import pi_assistant_is_aborted_turn
from .pi_log import pi_assistant_is_terminal_no_visible_response
from .pi_log import pi_assistant_text
from .pi_log import pi_log_row_is_transcript_excluded
from .pi_log import pi_user_text
from .rollout_events import _event_ts
from .rollout_events import _strip_oai_mem_citation_tail
from .rollout_events import _text_message_id
from .rollout_compaction import compaction_event
from .subagent_events import is_subagent_event_id


def _sidebar_conversation_ts(obj: dict[str, Any]) -> float | None:
    typ = obj.get("type")
    if typ == "message":
        if pi_user_text(obj):
            return _event_ts(obj)
        if pi_assistant_is_aborted_turn(obj):
            return None
        if pi_assistant_text(obj) or pi_assistant_error_text(obj) or pi_assistant_is_terminal_no_visible_response(obj):
            return _event_ts(obj)
        return None

    if typ == "oar_event":
        if obj.get("agentPath"):
            return None
        body = obj.get("body")
        if not isinstance(body, dict):
            return None
        kind = body.get("kind")
        if kind in ("turn_started", "user_message"):
            text = body.get("input")
            if isinstance(text, str) and text:
                return _event_ts(obj)
        elif kind == "text_delta":
            text = body.get("text")
            if isinstance(text, str) and text:
                return _event_ts(obj)
    return None


_TRANSCRIPT_BACKENDS = {
    row_type: backend
    for name in SUPPORTED_AGENT_BACKENDS
    for backend in (get_agent_backend(name),)
    for row_type in backend.capabilities.transcript_row_types
}


def _single_chat_event(obj: dict[str, Any]) -> dict[str, Any] | None:
    boundary = compaction_event(obj)
    if boundary is not None:
        return boundary
    typ = obj.get("type")
    backend = _TRANSCRIPT_BACKENDS.get(typ) if isinstance(typ, str) else None
    if backend is None:
        return None
    if backend.capabilities.filters_harness_messages and pi_log_row_is_transcript_excluded(obj):
        return None
    return backend.chat_event_from_log_row(obj)


def _pi_message_keeps_turn_busy(obj: dict[str, Any]) -> bool:
    return get_agent_backend("pi").message_keeps_turn_busy(obj)


def _chat_assistant_dedupe_key(event: dict[str, Any]) -> tuple[str, str] | None:
    if event.get("role") != "assistant":
        return None
    text = event.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    message_class = event.get("message_class")
    normalized_text = " ".join(_strip_oai_mem_citation_tail(text).split())
    if not normalized_text:
        return None
    return (str(message_class or ""), normalized_text)


def _dedupe_assistant_chat_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    last_assistant_key: tuple[str, str] | None = None
    seen_subagent_ids: set[str] = set()
    for event in events:
        role = event.get("role")
        if role == "user":
            last_assistant_key = None
            out.append(event)
            continue
        if role == "assistant":
            message_id = event.get("message_id")
            if is_subagent_event_id(message_id):
                if message_id in seen_subagent_ids:
                    continue
                seen_subagent_ids.add(message_id)
            key = _chat_assistant_dedupe_key(event)
            if key is not None and key == last_assistant_key:
                continue
            last_assistant_key = key
            out.append(event)
            continue
        out.append(event)
    return out


# User-facing text for a Pi turn that closed after a user message but produced
# no assistant output and no explicit error.
_NO_RESPONSE_TEXT = "No response."


def _build_no_response_event(obj: dict[str, Any]) -> dict[str, Any]:
    ts = _event_ts(obj)
    event: dict[str, Any] = {
        "role": "assistant",
        "text": _NO_RESPONSE_TEXT,
        "message_class": "info",
        "message_id": _text_message_id(message_class="info", text=_NO_RESPONSE_TEXT, ts=ts),
    }
    if ts is not None:
        event["ts"] = ts
    return event
