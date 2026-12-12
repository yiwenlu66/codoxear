from __future__ import annotations

from pathlib import Path
from typing import Any

from .pi_log import pi_context_token_update
from .pi_log import pi_token_update
from .rollout_jsonl import _read_jsonl_tail
from .token_signal import TOKEN_NONE
from .token_signal import TokenObservation
from .token_signal import token_update_observation


def _extract_token_observation(objs: list[dict[str, Any]]) -> TokenObservation:
    # Prefer the newest token signal in this batch.
    for obj in reversed(objs):
        if obj.get("type") == "oar_event" and not obj.get("agentPath"):
            body = obj.get("body")
            if isinstance(body, dict) and body.get("kind") == "usage":
                usage = body.get("usage")
                context = usage.get("context") if isinstance(usage, dict) else None
                if isinstance(context, dict):
                    tokens = context.get("tokens")
                    context_window = context.get("contextWindow")
                    if (
                        isinstance(tokens, int)
                        and not isinstance(tokens, bool)
                        and tokens >= 0
                        and isinstance(context_window, int)
                        and not isinstance(context_window, bool)
                        and context_window > 0
                    ):
                        return token_update_observation(
                            pi_context_token_update(
                                context_window=context_window,
                                tokens_in_context=tokens,
                            )
                        )
        if obj.get("type") == "oar_usage" and isinstance(obj.get("total"), dict):
            total = obj["total"]
            input_tokens, output_tokens = total.get("input"), total.get("output")
            if all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in (input_tokens, output_tokens)):
                # Cumulative input is not current context occupancy. Do not publish
                # tokens_in_context or invent a context window from these totals.
                token = {"context_tokens": input_tokens, "total_tokens": input_tokens + output_tokens}
                reasoning = total.get("reasoning")
                if isinstance(reasoning, int) and not isinstance(reasoning, bool) and reasoning >= 0:
                    token["reasoning_tokens"] = reasoning
                return token_update_observation(token)
        pi_token = pi_token_update(obj)
        if pi_token is not None:
            return token_update_observation(pi_token)
    return TOKEN_NONE


def _extract_token_update(objs: list[dict[str, Any]]) -> dict[str, Any] | None:
    return _extract_token_observation(objs).public_token


def _find_latest_token_observation(log_path: Path, max_scan_bytes: int = 32 * 1024 * 1024) -> TokenObservation:
    scan = min(256 * 1024, max_scan_bytes)
    if scan <= 0:
        return TOKEN_NONE
    while scan <= max_scan_bytes:
        observation = _extract_token_observation(_read_jsonl_tail(log_path, scan))
        if observation.observed:
            return observation
        scan *= 2
    return TOKEN_NONE


def _find_latest_token_update(log_path: Path, max_scan_bytes: int = 32 * 1024 * 1024) -> dict[str, Any] | None:
    return _find_latest_token_observation(log_path, max_scan_bytes=max_scan_bytes).public_token
