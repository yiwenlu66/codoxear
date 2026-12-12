"""Summary-free Pi compaction boundaries and in-window metadata enrichment."""
from __future__ import annotations

from typing import Any

from .pi_log import pi_usage_context_tokens
from .rollout_events import _event_ts, _text_message_id


def nonnegative_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def compaction_event(obj: dict[str, Any]) -> dict[str, Any] | None:
    if obj.get("type") != "compaction":
        return None
    metadata: dict[str, Any] = {}
    before = nonnegative_int(obj.get("tokensBefore"))
    if before is not None:
        metadata["tokens_before"] = before
    # fromHook records an extension override, not the trigger. Pi's manual
    # /compact is intercepted by the TUI and neither it nor reason persists.
    event: dict[str, Any] = {"role": "system", "kind": "compaction", **metadata}
    ts = _event_ts(obj)
    if ts is not None:
        event["ts"] = ts
    entry_id = obj.get("id", "")
    if ts is not None or entry_id:
        event["message_id"] = "compaction:" + _text_message_id(
            message_class="compaction", text=f"pi:{entry_id}", ts=ts
        )
    return event


def enrich_compaction_events(rows: list[tuple[dict[str, Any], dict[str, Any] | None]]) -> list[dict[str, Any]]:
    """Use only records already in the projection window; never read a file.

    Pi's compaction usage is the summarizer's usage, not the new context size.
    The first subsequent assistant usage.totalTokens supplies the latter. A
    partial window cannot prove a kept count, so omit it unless the named entry
    is present (including non-visible/tool entries, whose visible count is zero).
    """
    out: list[dict[str, Any]] = []
    visible = 0
    entry_counts: dict[str, int] = {}
    pending_pi: dict[str, Any] | None = None
    for obj, event in rows:
        entry_id = obj.get("id")
        if isinstance(entry_id, str):
            entry_counts[entry_id] = visible
        if obj.get("type") == "compaction" and event is not None:
            pending_pi = event
            first = obj.get("firstKeptEntryId")
            if isinstance(first, str) and first in entry_counts:
                event["kept_messages"] = visible - entry_counts[first]
        elif obj.get("type") == "message" and pending_pi is not None:
            message = obj.get("message")
            if (
                isinstance(message, dict)
                and message.get("role") == "assistant"
                and message.get("stopReason") not in ("aborted", "error")
            ):
                after = pi_usage_context_tokens(message.get("usage"))
                if after is not None:
                    pending_pi["tokens_after"] = after
                    pending_pi = None
        if event is not None:
            out.append(event)
            if event.get("role") in ("user", "assistant"):
                visible += 1
    return out
