from __future__ import annotations

from typing import Any

from .pi_log import pi_assistant_thinking_count
from .pi_log import pi_assistant_reasoning_tokens
from .pi_log import pi_assistant_tool_invocation_count
from .pi_log import pi_assistant_is_aborted_turn
from .pi_log import pi_user_text
from .rollout_chat_events import _single_chat_event
from .rollout_compaction import enrich_compaction_events
from .subagent_events import is_subagent_event_id


def _extract_chat_events(
    objs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, bool], dict[str, Any]]:
    """Normalize ordered Pi/OAR rows into events and turn aggregates."""
    projected_rows: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    total_thinking = 0
    total_thinking_tokens = 0
    total_tools = 0
    total_system = 0
    turn_start = False
    turn_end = False
    turn_aborted = False
    tool_names: set[str] = set()
    last_tool: str | None = None
    seen_subagent_ids: set[str] = set()
    for obj in objs:
        typ = obj.get("type")
        event = _single_chat_event(obj)
        if event is not None:
            message_id = event.get("message_id")
            if is_subagent_event_id(message_id):
                if message_id in seen_subagent_ids:
                    event = None
                else:
                    seen_subagent_ids.add(message_id)
        projected_rows.append((obj, event))

        if typ == "oar_event":
            if obj.get("agentPath"):
                continue
            body = obj.get("body")
            if not isinstance(body, dict):
                continue
            kind = body.get("kind")
            if kind in ("turn_started", "user_message"):
                user_text = body.get("input")
                if isinstance(user_text, str) and user_text:
                    turn_start = True
                continue
            if kind == "reasoning":
                total_thinking += 1
                continue
            if kind == "tool_call_started":
                total_tools += 1
                tool = body.get("tool")
                if isinstance(tool, str) and tool:
                    tool_names.add(tool)
                    last_tool = tool
                continue
            if kind == "turn_ended":
                outcome = body.get("outcome")
                if isinstance(outcome, dict) and outcome.get("kind") == "aborted":
                    turn_aborted = True
                else:
                    turn_end = True
                continue
            continue

        if typ == "custom_message":
            # Harness delivery resumes the parent agent after a subagent update,
            # but is structurally excluded from every transcript projection.
            turn_start = True
            continue

        if typ == "message":
            user_text = pi_user_text(obj)
            if isinstance(user_text, str) and user_text:
                turn_start = True
                continue

            tool_count = pi_assistant_tool_invocation_count(obj)
            thinking_count = pi_assistant_thinking_count(obj)
            reasoning_tokens = pi_assistant_reasoning_tokens(obj)
            if thinking_count > 0:
                total_thinking += thinking_count
            if reasoning_tokens > 0:
                total_thinking_tokens += reasoning_tokens
            if tool_count > 0:
                total_tools += tool_count
                tool_names.add("pi_tool")
                last_tool = "pi_tool"
            if pi_assistant_is_aborted_turn(obj):
                turn_aborted = True
            elif event is not None and event.get("message_class") == "final_response":
                turn_end = True

    return (
        enrich_compaction_events(projected_rows),
        {"thinking": total_thinking, "thinking_tokens": total_thinking_tokens, "tool": total_tools, "system": total_system},
        {"turn_start": turn_start, "turn_end": turn_end, "turn_aborted": turn_aborted},
        {"tool_names": sorted(tool_names), "last_tool": last_tool},
    )
