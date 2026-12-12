from __future__ import annotations

import json
from typing import Any, Iterable, TypedDict

from .pi_message import pi_assistant_content_parts, pi_log_row_is_transcript_excluded, pi_tool_result_id


class ActivityPeek(TypedDict):
    # label is None only in the flip-only signal {label: None, running: False}:
    # "the call you are showing finished; keep the text, drop the marker".
    label: str | None
    running: bool


def _label(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= 120 else text[:119].rstrip() + "…"


def _first_line(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return next((line.strip() for line in value.splitlines() if line.strip()), "")


def _scalar(value: Any) -> str:
    if isinstance(value, str):
        return _first_line(value)
    if isinstance(value, (int, float, bool)):
        return str(value)
    return ""


def format_tool_label(name: str, args: Any) -> str:
    """Format a compact hint, never a serialization of a tool's full input."""
    name = name.strip().lower()
    tool = name.rsplit(".", 1)[-1]
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, RecursionError):
            args = None
    if not isinstance(args, dict):
        return _label(name)

    def first(*keys: str) -> str:
        return next((text for key in keys if (text := _scalar(args.get(key)))), "")

    detail = ""
    if tool in {"bash", "shell", "exec", "exec_command", "local_shell_call", "shell_command", "run_command"}:
        name = "bash"
        command = next((args[key] for key in ("command", "cmd", "CommandLine") if args.get(key) is not None), None)
        if isinstance(command, list) and all(isinstance(part, str) for part in command):
            command = " ".join(command)
        detail = _first_line(command)
    elif tool in {"read", "write", "edit", "str_replace", "apply_patch", "read_file", "write_file"}:
        detail = first("path", "file_path", "file", "filename")
    elif tool in {"grep", "search", "glob"}:
        detail = first("pattern", "query", "search_pattern")
    elif "web" in tool or tool in {"fetch", "browse"}:
        detail = first("url", "query", "search_query")
    elif "subagent" in tool or tool in {"task", "agent"}:
        name = "subagent"
        detail = first("task", "description", "prompt")
    else:
        detail = next((text for value in args.values() if (text := _scalar(value))), "")
    return _label(f"{name}: {detail}" if detail else name)


def _row_updates(obj: dict[str, Any]) -> Iterable[tuple[str, str | None, str]]:
    """Yield ordered (kind, call id, label) updates using backend-owned helpers."""
    if obj.get("type") == "oar_event" and isinstance(obj.get("body"), dict):
        body = obj["body"]
        kind = body.get("kind")
        call_id = body.get("callId") if isinstance(body.get("callId"), str) else None
        if kind == "tool_call_started" and isinstance(body.get("tool"), str) and body["tool"].strip():
            yield "call", call_id, format_tool_label(body["tool"], body.get("input"))
        elif kind == "tool_call_ended":
            yield "result", call_id, ""
        elif kind == "reasoning" and isinstance(body.get("content"), dict) and body["content"].get("kind") == "text":
            yield "thinking", None, "thinking"
        return
    for part in pi_assistant_content_parts(obj):
        kind = part.get("type")
        if kind == "toolCall":
            name = part.get("name")
            if isinstance(name, str) and name.strip():
                call_id = part.get("id")
                yield "call", call_id if isinstance(call_id, str) else None, format_tool_label(
                    name, part.get("arguments")
                )
        elif kind == "thinking":
            text = _first_line(part.get("thinking"))
            yield "thinking", None, _label(f"thinking: {text}" if text else "thinking")

    pi_result = pi_tool_result_id(obj)
    if pi_result is not None:
        yield "result", pi_result, ""


def scan_window_activity(objs: Iterable[Any]) -> tuple[bool, ActivityPeek | None]:
    """Project ephemeral activity from exactly this window, without carried state.

    A tool result never hides its call: fast tools execute inside one read
    window, so clearing on the result would erase the call before it is ever
    displayed. Instead a matching result flips the call to not-running, and a
    result whose call is outside the window emits a flip-only signal
    (``label=None``) telling the client to drop the running marker from the
    call it is already showing. A result for an older parallel call changes
    nothing.
    """
    relevant = False
    activity: ActivityPeek | None = None
    latest_call: str | None = None
    for obj in objs:
        if not isinstance(obj, dict):
            continue
        # The peek is transcript chrome: harness/intercom traffic that every
        # transcript projection filters out must not surface here either.
        if pi_log_row_is_transcript_excluded(obj):
            continue
        for kind, call_id, label in _row_updates(obj):
            relevant = True
            if kind == "call":
                latest_call = call_id
                activity = {"label": label, "running": True}
            elif kind == "thinking":
                activity = {"label": label, "running": False}
            elif activity is not None and activity.get("running") and (call_id is None or call_id == latest_call):
                activity = {"label": activity["label"], "running": False}
            elif activity is None:
                activity = {"label": None, "running": False}
    return relevant, activity
