from __future__ import annotations

from typing import Any

from .pi_log import pi_assistant_error_text
from .pi_log import pi_assistant_is_aborted_turn
from .pi_log import pi_assistant_is_final_turn_end
from .pi_log import pi_assistant_text
from .pi_log import pi_log_row_is_transcript_excluded
from .rollout_events import _event_ts
from .rollout_events import _strip_oai_mem_citation_tail
from .rollout_events import _text_message_id
from .voice_push_state import ClassifiedAssistantMessage


def _extract_delivery_messages(objs: list[dict[str, Any]]) -> list[ClassifiedAssistantMessage]:
    out: list[ClassifiedAssistantMessage] = []
    seen: set[str] = set()
    last_text_key: tuple[str, str] | None = None

    for idx, obj in enumerate(objs):
        if not isinstance(obj, dict):
            continue
        typ = obj.get("type")
        message_class: str | None = None
        text = ""
        # Delivery reuses the transcript's structural exclusion: harness
        # coordination rows are agent-internal traffic and never speakable.
        if pi_log_row_is_transcript_excluded(obj):
            continue
        if typ == "oar_event":
            if obj.get("agentPath"):
                continue
            body = obj.get("body")
            if not isinstance(body, dict) or body.get("kind") != "text_delta":
                continue
            raw_text = body.get("text")
            if not isinstance(raw_text, str) or not raw_text.strip():
                continue
            text = raw_text
            has_later_tool = False
            for later in objs[idx + 1:]:
                if not isinstance(later, dict) or later.get("type") != "oar_event" or later.get("agentPath"):
                    continue
                later_body = later.get("body")
                if not isinstance(later_body, dict):
                    continue
                later_kind = later_body.get("kind")
                if later_kind in ("turn_ended", "turn_started"):
                    break
                if later_kind == "tool_call_started":
                    has_later_tool = True
                    break
            message_class = "commentary" if has_later_tool else "final_response"
        elif typ == "message":
            if pi_assistant_is_aborted_turn(obj):
                continue
            # A failed attempt is an error notice, not a deliverable message: Pi
            # retries the request, so any text it streamed is superseded.
            if pi_assistant_error_text(obj):
                continue
            text = pi_assistant_text(obj) or ""
            if not text.strip():
                continue
            message_class = "final_response" if pi_assistant_is_final_turn_end(obj) else "commentary"
        else:
            continue
        text = _strip_oai_mem_citation_tail(text)
        if not text.strip():
            continue
        ts = _event_ts(obj)
        normalized_text = " ".join(text.split())
        text_key = (str(message_class), normalized_text)
        if last_text_key == text_key:
            continue
        message_id = _text_message_id(message_class=message_class, text=text, ts=ts)
        if message_id in seen:
            continue
        seen.add(message_id)
        last_text_key = text_key
        out.append(ClassifiedAssistantMessage(message_id=message_id, message_class=message_class, text=text, ts=ts))
    return out
