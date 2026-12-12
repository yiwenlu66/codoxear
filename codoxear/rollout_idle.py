from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .pi_log import pi_assistant_error_text
from .pi_log import pi_assistant_is_aborted_turn
from .pi_log import pi_assistant_is_final_turn_end
from .pi_log import pi_assistant_is_terminal_no_visible_response
from .pi_log import pi_assistant_text
from .pi_log import pi_assistant_thinking_count
from .pi_log import pi_assistant_reasoning_tokens
from .pi_log import pi_assistant_tool_invocation_count
from .pi_log import pi_message_role
from .pi_log import pi_user_is_agent_internal_delivery
from .pi_log import pi_user_text
from .rollout_chat_batch import _extract_chat_events
from .rollout_chat_events import _pi_message_keeps_turn_busy
from .rollout_chat_events import _sidebar_conversation_ts
from .rollout_events import _event_ts
from .rollout_jsonl import _iter_jsonl_objects_reverse
from .rollout_jsonl import _read_jsonl_tail
from .rollout_tokens import _extract_token_observation


def _has_assistant_output_text(obj: dict[str, Any]) -> bool:
    if obj.get("type") == "message":
        return bool(pi_assistant_text(obj))
    if obj.get("type") == "oar_event" and not obj.get("agentPath"):
        body = obj.get("body")
        return bool(
            isinstance(body, dict)
            and body.get("kind") == "text_delta"
            and isinstance(body.get("text"), str)
            and body.get("text")
        )
    return False


@dataclass(frozen=True)
class LogChunkTurnState:
    turn_open: bool
    counters_reset: bool


def _analyze_log_chunk(
    objs: list[dict[str, Any]],
    *,
    initial_turn_open: bool = False,
) -> tuple[int, int, int, int, float | None, Any, list[dict[str, Any]], LogChunkTurnState]:
    d_th = 0
    d_thinking_tokens = 0
    d_tools = 0
    d_sys = 0
    last_chat_ts: float | None = None
    token_update = _extract_token_observation(objs)
    chat_events, _meta, _flags, _diag = _extract_chat_events(objs)
    turn_open = bool(initial_turn_open)
    counters_reset = False

    def open_on_user_message(*, reset_counters: bool) -> None:
        nonlocal d_th, d_thinking_tokens, d_tools, d_sys, turn_open, counters_reset
        if not turn_open and reset_counters:
            d_th = 0
            d_thinking_tokens = 0
            d_tools = 0
            d_sys = 0
            counters_reset = True
        turn_open = True

    for obj in objs:
        typ = obj.get("type")
        sidebar_ts = _sidebar_conversation_ts(obj)
        if sidebar_ts is not None:
            last_chat_ts = sidebar_ts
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
                    open_on_user_message(reset_counters=True)
                continue
            if kind == "reasoning":
                d_th += 1
                turn_open = True
                continue
            if kind == "tool_call_started":
                d_tools += 1
                turn_open = True
                continue
            if kind == "tool_call_ended":
                turn_open = True
                continue
            if kind == "turn_ended":
                turn_open = False
                continue
            continue
        if typ == "message":
            if pi_user_text(obj):
                open_on_user_message(reset_counters=not pi_user_is_agent_internal_delivery(obj))
                continue
            d_th += pi_assistant_thinking_count(obj)
            d_thinking_tokens += pi_assistant_reasoning_tokens(obj)
            d_tools += pi_assistant_tool_invocation_count(obj)
            if pi_assistant_error_text(obj):
                turn_open = True
            elif (
                pi_assistant_is_aborted_turn(obj)
                or pi_assistant_is_final_turn_end(obj)
                or pi_assistant_is_terminal_no_visible_response(obj)
            ):
                turn_open = False
            elif (
                pi_message_role(obj) == "toolResult"
                or pi_assistant_tool_invocation_count(obj) > 0
                or pi_assistant_thinking_count(obj) > 0
            ):
                turn_open = True

    return (
        d_th,
        d_thinking_tokens,
        d_tools,
        d_sys,
        last_chat_ts,
        token_update,
        chat_events,
        LogChunkTurnState(turn_open=turn_open, counters_reset=counters_reset),
    )


def _last_conversation_ts_from_tail(
    log_path: Path,
    *,
    max_scan_bytes: int | None = None,
) -> float | None:
    # Recover the last conversation timestamp exactly by scanning backward.
    _ = max_scan_bytes
    for obj in _iter_jsonl_objects_reverse(log_path):
        ts = _sidebar_conversation_ts(obj)
        if ts is not None:
            return ts
    return None


def _oar_idle_signal(obj: dict[str, Any]) -> tuple[bool, bool] | None:
    """Return (observed, idle) for a primary OAR row, or None if irrelevant."""
    typ = obj.get("type")
    if typ in ("oar_error", "oar_session_end"):
        return True, True
    if typ != "oar_event" or obj.get("agentPath"):
        return None
    body = obj.get("body")
    if not isinstance(body, dict):
        return None
    kind = body.get("kind")
    if kind in ("turn_started", "user_message"):
        text = body.get("input")
        return (True, False) if isinstance(text, str) and text else None
    if kind == "turn_ended":
        return True, True
    if kind in ("text_delta", "reasoning", "tool_call_started", "tool_call_ended", "turn_active"):
        return True, False
    return None


def _compute_idle_from_log(path: Path, max_scan_bytes: int = 8 * 1024 * 1024) -> bool | None:
    sz = int(path.stat().st_size)
    scan = min(256 * 1024, max_scan_bytes)
    if scan <= 0:
        return None
    objs: list[dict[str, Any]] = []
    saw_terminal_signal = False
    idle = True

    while True:
        objs = _read_jsonl_tail(path, scan)
        saw_terminal_signal = False
        idle = True
        for obj in objs:
            typ = obj.get("type")
            if typ == "message":
                if pi_user_text(obj):
                    saw_terminal_signal = True
                    idle = False
                    continue
                if pi_assistant_is_aborted_turn(obj):
                    saw_terminal_signal = True
                    idle = True
                    continue
                if pi_assistant_text(obj):
                    saw_terminal_signal = True
                    idle = pi_assistant_is_final_turn_end(obj)
                    continue
                if pi_assistant_error_text(obj):
                    # Pi emits this row before an automatic retry but does not
                    # encode whether a retry will follow.
                    saw_terminal_signal = True
                    idle = False
                    continue
                if pi_assistant_is_terminal_no_visible_response(obj):
                    saw_terminal_signal = True
                    idle = True
                    continue
                if _pi_message_keeps_turn_busy(obj):
                    saw_terminal_signal = True
                    idle = False
                    continue
            oar_signal = _oar_idle_signal(obj)
            if oar_signal is not None:
                saw_terminal_signal, idle = oar_signal

        if saw_terminal_signal or scan >= max_scan_bytes:
            break
        scan *= 2

    if not objs:
        return None
    if not saw_terminal_signal:
        return True if sz <= 128 * 1024 else False
    return idle


def _last_chat_role_ts_from_tail(
    path: Path,
    *,
    max_scan_bytes: int,
    final_assistant_only: bool = False,
) -> tuple[str, float] | None:
    scan = 256 * 1024
    while scan <= max_scan_bytes:
        objs = _read_jsonl_tail(path, scan)
        last_user: tuple[int, float | None] | None = None
        last_assistant: tuple[int, float | None] | None = None
        last_nonfinal_assistant: tuple[int, float | None] | None = None

        def remember_assistant(idx: int, ts: float | None, *, final: bool) -> None:
            nonlocal last_assistant, last_nonfinal_assistant
            if final:
                last_assistant = (idx, ts)
            elif final_assistant_only:
                last_nonfinal_assistant = (idx, ts)
            else:
                last_assistant = (idx, ts)

        for i, obj in enumerate(objs):
            typ = obj.get("type")
            if typ == "message":
                if pi_user_text(obj):
                    last_user = (i, _event_ts(obj))
                    continue
                if pi_assistant_is_aborted_turn(obj):
                    continue
                if pi_assistant_text(obj) or pi_assistant_error_text(obj) or pi_assistant_is_terminal_no_visible_response(obj) or _pi_message_keeps_turn_busy(obj):
                    remember_assistant(
                        i,
                        _event_ts(obj),
                        final=pi_assistant_is_final_turn_end(obj) or pi_assistant_is_terminal_no_visible_response(obj),
                    )
                    continue
            if typ == "oar_event" and not obj.get("agentPath"):
                body = obj.get("body")
                if not isinstance(body, dict):
                    continue
                kind = body.get("kind")
                if kind in ("turn_started", "user_message"):
                    text = body.get("input")
                    if isinstance(text, str) and text:
                        last_user = (i, _event_ts(obj))
                elif kind == "text_delta" and _has_assistant_output_text(obj):
                    remember_assistant(i, _event_ts(obj), final=False)
            elif typ == "oar_error":
                remember_assistant(i, _event_ts(obj), final=True)

        best: tuple[str, tuple[int, float | None]] | None = None
        if last_user is not None:
            best = ("user", last_user)
        if last_assistant is not None and (best is None or last_assistant[0] > best[1][0]):
            best = ("assistant", last_assistant)
        if last_nonfinal_assistant is not None and (best is None or last_nonfinal_assistant[0] > best[1][0]):
            best = ("assistant_nonfinal", last_nonfinal_assistant)
        if best is not None:
            role, (_i, ts) = best
            if role == "assistant_nonfinal" or ts is None:
                return None
            return (role, float(ts))
        scan *= 2
    return None
