"""Native Pi fixture rows used by backend-neutral transcript tests.

The helpers accept the old generic fixture vocabulary and return only Pi JSONL
objects. They are test-data builders, never production parsers.
"""
from __future__ import annotations

from typing import Any


def _text_content(text: Any) -> list[dict[str, str]]:
    return [{"type": "text", "text": text}] if isinstance(text, str) and text else []


def _assistant(text: Any = "", *, final: bool = True, thinking: Any = None, tool: dict | None = None,
               stop_reason: str | None = None, usage: dict | None = None, message: dict | None = None) -> dict:
    body = dict(message or {})
    body["role"] = "assistant"
    content = []
    if thinking is not None:
        content.append({"type": "thinking", "thinking": thinking if isinstance(thinking, str) else ""})
    if tool is not None:
        content.append(tool)
    content.extend(_text_content(text))
    body["content"] = content
    if stop_reason is not None:
        body["stopReason"] = stop_reason
    elif "stopReason" not in body:
        body["stopReason"] = "stop" if final else "toolUse"
    if usage is not None:
        body["usage"] = usage
    return {"type": "message", "message": body}


def _user(text: Any, *, message: dict | None = None) -> dict:
    body = dict(message or {})
    body["role"] = "user"
    body["content"] = _text_content(text)
    return {"type": "message", "message": body}


def _usage_from_old(usage: Any) -> dict | None:
    if not isinstance(usage, dict):
        return None
    out = {}
    for old, new in (("input_tokens", "input"), ("output_tokens", "output"),
                     ("cache_read_input_tokens", "cacheRead"), ("cache_creation_input_tokens", "cacheWrite"),
                     ("reasoning_output_tokens", "reasoning"), ("total_tokens", "totalTokens")):
        value = usage.get(old)
        if isinstance(value, int) and not isinstance(value, bool):
            out[new] = value
    return out or None


def _as_pi_impl(obj: Any) -> Any:
    if not isinstance(obj, dict):
        return obj
    typ = obj.get("type")
    if typ in ("message", "custom_message", "compaction", "model_change", "thinking_level_change", "session_info") or (isinstance(typ, str) and (typ.startswith("oar_") or typ == "session")):
        return obj
    if typ == "session_meta":
        payload = obj.get("payload")
        if not isinstance(payload, dict):
            return {}
        return {"type": "session", **payload}
    if typ == "turn_context":
        payload = obj.get("payload")
        if not isinstance(payload, dict):
            return {}
        return {"type": "model_change", "provider": payload.get("model_provider") or "pi", "modelId": payload.get("model")}
    if typ == "custom-title":
        return {"type": "session_info", "name": obj.get("customTitle")}

    if typ == "event_msg":
        payload = obj.get("payload")
        if not isinstance(payload, dict):
            return {}
        kind = payload.get("type")
        if kind == "user_message":
            return _user(payload.get("message"))
        if kind == "agent_message":
            return _assistant(payload.get("message"), final=payload.get("phase") == "final_answer")
        if kind == "agent_reasoning":
            return _assistant(thinking=payload.get("text") or payload.get("message") or "", final=False)
        if kind == "exec_command_begin":
            return _assistant(final=False, tool={"type": "toolCall", "id": payload.get("call_id"), "name": "bash", "arguments": payload})
        if kind == "exec_command_end":
            return {"type": "message", "message": {"role": "toolResult", "toolCallId": payload.get("call_id"), "content": []}}
        if kind in ("turn_aborted", "thread_rolled_back"):
            return _assistant(stop_reason="aborted")
        if kind in ("task_complete", "turn_complete"):
            last = payload.get("last_agent_message")
            return _assistant(last, final=True) if isinstance(last, str) and last else {}
        if kind in ("error", "stream_error", "warning"):
            return _assistant(payload.get("message") or payload.get("error") or kind, stop_reason="error")
        if kind == "token_count":
            info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
            usage = info.get("last_token_usage") if isinstance(info.get("last_token_usage"), dict) else {}
            return _assistant(usage=_usage_from_old(usage), message={"provider": "pi", "model": "fixture"})
        return {}

    if typ == "response_item":
        payload = obj.get("payload")
        if not isinstance(payload, dict):
            return {}
        kind = payload.get("type")
        if kind == "message":
            role = payload.get("role")
            content = payload.get("content")
            texts = [part.get("text") for part in content if isinstance(part, dict) and part.get("type") in ("output_text", "input_text", "text")] if isinstance(content, list) else []
            text = "".join(text for text in texts if isinstance(text, str))
            if role == "assistant":
                return _assistant(text, final=payload.get("phase") == "final_answer" or payload.get("end_turn") is True, usage=_usage_from_old(payload.get("usage")), message={k: v for k, v in (("provider", payload.get("provider")), ("model", payload.get("model"))) if v is not None})
            if role == "user":
                return _user(text)
            return {}
        if kind == "reasoning":
            summary = payload.get("summary")
            text = ""
            if isinstance(summary, list):
                text = next((part.get("text") for part in summary if isinstance(part, dict) and isinstance(part.get("text"), str) and part.get("text")), "")
            elif isinstance(summary, str):
                text = summary
            return _assistant(thinking=text, final=False)
        if kind in ("function_call", "custom_tool_call"):
            name = payload.get("name")
            if not isinstance(name, str) or not name.strip():
                return {}
            tool = {"type": "toolCall", "id": payload.get("call_id"), "name": name, "arguments": payload.get("arguments") or payload.get("input") or {}}
            return _assistant(final=False, tool=tool)
        if kind in ("function_call_output", "custom_tool_call_output"):
            return {"type": "message", "message": {"role": "toolResult", "toolCallId": payload.get("call_id"), "content": _text_content(payload.get("output"))}}
        if kind == "local_shell_call":
            return _assistant(final=False, tool={"type": "toolCall", "id": payload.get("call_id"), "name": "bash", "arguments": payload.get("action") or {}})
        if kind == "web_search_call":
            return _assistant(final=False, tool={"type": "toolCall", "id": payload.get("call_id"), "name": "web_search", "arguments": payload})
        return {}

    if typ == "user":
        message = obj.get("message") if isinstance(obj.get("message"), dict) else {}
        content = message.get("content")
        if message.get("role") == "toolResult" or (isinstance(content, list) and any(isinstance(part, dict) and part.get("type") == "tool_result" for part in content)):
            first = content[0] if isinstance(content, list) and content and isinstance(content[0], dict) else {}
            return {"type": "message", "message": {"role": "toolResult", "toolCallId": first.get("tool_use_id"), "content": _text_content(first.get("content"))}}
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "".join(part.get("text") for part in content if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str))
        else:
            text = ""
        return _user(text)

    if typ == "assistant":
        message = obj.get("message") if isinstance(obj.get("message"), dict) else {}
        content = message.get("content")
        text_parts = []
        thinking_parts = []
        tools = []
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
                elif part.get("type") == "thinking":
                    thinking_parts.append(part.get("thinking") or "")
                elif part.get("type") == "tool_use":
                    tools.append({"type": "toolCall", "id": part.get("id"), "name": part.get("name") or "tool", "arguments": part.get("input") or {}})
        body = dict(message)
        body["role"] = "assistant"
        body["content"] = [
            *({"type": "thinking", "thinking": text} for text in thinking_parts),
            *tools,
            *_text_content("".join(text_parts)),
        ]
        stop = message.get("stop_reason")
        body["stopReason"] = "stop" if stop in ("end_turn", "stop", "stop_sequence") else (stop or "toolUse")
        usage = _usage_from_old(message.get("usage"))
        if usage is not None:
            body["usage"] = usage
        return {"type": "message", "message": body}

    if typ == "system":
        subtype = obj.get("subtype")
        if subtype == "turn_duration":
            return {}
        if subtype == "api_error":
            return _assistant(stop_reason="error", message={"errorMessage": obj.get("error") or "API error"})
        if subtype == "compact_boundary":
            compact = obj.get("compactMetadata") if isinstance(obj.get("compactMetadata"), dict) else {}
            return {"type": "compaction", "tokensBefore": compact.get("preTokens")}
        return {}

    if typ in ("compacted", "context_compacted"):
        return {"type": "compaction"}
    return obj


def as_pi(obj: Any) -> Any:
    result = _as_pi_impl(obj)
    if isinstance(result, dict) and result is not obj and isinstance(obj, dict):
        for key in ("id", "parentId", "ts", "timestamp"):
            if key in obj and key not in result:
                result[key] = obj[key]
    return result


def as_pi_rows(objs: list[Any]) -> list[Any]:
    return [as_pi(obj) for obj in objs]
