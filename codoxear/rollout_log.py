from __future__ import annotations

from .pi_log import pi_log_row_is_transcript_excluded

import threading
from pathlib import Path
from typing import Any

from .activity_peek import ActivityPeek, scan_window_activity
from .cc_log import cc_assistant_is_final_turn_end
from .cc_log import cc_assistant_pending_tool_use_ids
from .cc_log import cc_assistant_text
from .cc_log import cc_assistant_thinking_count
from .cc_log import cc_apply_tool_result_to_pending
from .cc_log import cc_assistant_tool_use_count
from .cc_log import cc_current_turn_state_before
from .cc_log import cc_is_turn_end
from .cc_log import cc_message_role
from .cc_log import cc_system_api_error_is_terminal
from .cc_log import cc_user_text
from .pi_log import pi_assistant_thinking_count
from .pi_log import pi_assistant_tool_use_count
from .pi_log import pi_assistant_error_text
from .pi_log import pi_assistant_is_aborted_turn
from .pi_log import pi_assistant_text
from .pi_log import pi_assistant_is_final_turn_end
from .pi_log import pi_message_role
from .pi_log import pi_user_text
from .voice_push_state import ClassifiedAssistantMessage
from .rollout_jsonl import JsonlRecord
from .rollout_jsonl import _committed_jsonl_boundary
from .rollout_jsonl import _iter_jsonl_objects_reverse
from .rollout_jsonl import _iter_jsonl_records_reverse
from .rollout_jsonl import _parse_jsonl_line
from .rollout_jsonl import _read_jsonl_records_from_offset
from .rollout_jsonl import _read_jsonl_tail
from .rollout_events import _codex_error_affects_turn_status
from .rollout_events import _codex_event_text
from .rollout_events import _codex_user_item_text
from .rollout_events import _event_ts
from .rollout_events import _parse_iso8601_to_epoch
from .rollout_events import _strip_oai_mem_citation_tail
from .rollout_events import _text_message_id
from .rollout_chat_events import _cc_message_keeps_turn_busy
from .rollout_chat_events import _chat_assistant_dedupe_key
from .rollout_chat_events import _dedupe_assistant_chat_events
from .rollout_chat_events import _inject_no_response_events
from .rollout_chat_events import _pi_message_keeps_turn_busy
from .rollout_chat_events import _sidebar_conversation_ts
from .rollout_chat_events import _single_chat_event
from .rollout_chat_events import _update_cc_pending_tool_ids
from .rollout_tokens import _extract_token_observation
from .rollout_tokens import _extract_token_update
from .rollout_tokens import _find_latest_token_update
from .rollout_tokens import _find_latest_turn_context
from .rollout_delivery import _extract_delivery_messages
from .rollout_idle import _analyze_log_chunk
from .rollout_idle import _compute_cc_idle_from_current_turn
from .rollout_idle import _compute_idle_from_log
from .rollout_idle import _has_assistant_output_text
from .rollout_idle import _last_chat_role_ts_from_tail
from .rollout_idle import _last_conversation_ts_from_tail
from .rollout_chat_batch import _extract_chat_events
from .rollout_compaction import codex_compaction_source, enrich_compaction_events


def _with_chat_position(event: dict[str, Any], *, before_byte: int | None = None) -> dict[str, Any]:
    if before_byte is None:
        return event
    out = dict(event)
    out["_before_byte"] = int(before_byte)
    if out.get("kind") == "compaction":
        # Position is unique even for timestamp-less legacy boundaries.
        out.setdefault("message_id", f"compaction:{before_byte}")
    return out


















def _records_contain_claude_code_rows(records: list[JsonlRecord]) -> bool:
    """Whether a window needs Claude's carried pending-tool state."""
    return any(record.obj.get("type") in {"user", "assistant", "system"} for record in records)


def _cc_pending_tool_ids_before(log_path: Path, before: int, *, max_scan_bytes: int | None = None) -> set[str]:
    before = max(0, int(before))
    if before <= 0 or (max_scan_bytes is not None and max_scan_bytes <= 0):
        return set()
    lower_bound = max(0, before - int(max_scan_bytes)) if max_scan_bytes is not None else 0
    newest_first: list[JsonlRecord] = []
    for record in _iter_jsonl_records_reverse(log_path, before=before):
        if max_scan_bytes is not None and record.end <= lower_bound:
            break
        newest_first.append(record)
        if record.obj.get("type") == "user" and cc_user_text(record.obj):
            break
    pending: set[str] = set()
    for record in reversed(newest_first):
        _update_cc_pending_tool_ids(record.obj, pending)
    return pending


_TAIL_PAGE_MAX_SCAN_BYTES = 8 * 1024 * 1024
_TAIL_PAGE_CACHE_MAX_ENTRIES = 64
_TAIL_PAGE_CACHE: dict[tuple[str, int, int, int], tuple[list[dict[str, Any]], int, int, bool, ActivityPeek | None]] = {}
_TAIL_PAGE_CACHE_ORDER: list[tuple[str, int, int, int]] = []
_TAIL_PAGE_CACHE_LOCK = threading.Lock()


def _read_chat_page_reverse(
    log_path: Path,
    *,
    limit: int,
    before_byte: int | None = None,
    skip_events: int = 0,
) -> tuple[list[dict[str, Any]], int, bool, int, list[JsonlRecord]]:
    size = int(log_path.stat().st_size)
    end = _committed_jsonl_boundary(log_path, size) if before_byte is None else max(0, min(int(before_byte), size))
    page_limit = max(0, int(limit))
    skip = max(0, int(skip_events))
    scan_limit = _TAIL_PAGE_MAX_SCAN_BYTES if before_byte is None else None
    lower_bound = max(0, end - scan_limit) if scan_limit is not None else 0
    if page_limit <= 0 or end <= 0:
        return [], 0, False, end, []

    newest_first_records: list[JsonlRecord] = []
    skipped = 0
    kept_events = 0
    has_older = False
    for record in _iter_jsonl_records_reverse(log_path, before=end):
        if scan_limit is not None and record.start < lower_bound:
            has_older = lower_bound > 0
            break
        event = _single_chat_event(record.obj)
        if event is not None:
            if skipped < skip:
                skipped += 1
                continue
            if kept_events >= page_limit:
                has_older = True
                break
            kept_events += 1
        if skipped >= skip:
            newest_first_records.append(record)

    if scan_limit is not None and not has_older and lower_bound > 0 and newest_first_records:
        # A bounded tail can stop before the page limit only when the scan
        # reached the lower bound. The first retained record is a valid,
        # line-aligned history cursor; older content is loaded on demand.
        has_older = newest_first_records[-1].start > 0

    records = list(reversed(newest_first_records))
    initial_pending = (
        _cc_pending_tool_ids_before(log_path, records[0].start)
        if records and _records_contain_claude_code_rows(records)
        else set()
    )
    prior_user_byte, prior_turn_has_assistant = (
        _prior_open_turn_context(log_path, records[0].start) if records else (None, False)
    )
    events = _extract_positioned_chat_events(
        records,
        initial_cc_pending_tool_ids=initial_pending,
        prior_user_byte=prior_user_byte,
        prior_turn_has_assistant=prior_turn_has_assistant,
        log_path=log_path,
    )
    next_before = records[0].start if records else (lower_bound if scan_limit is not None else 0)
    if events:
        next_before = min(next_before, events[0].get("_before_byte", next_before))
    return events, next_before, has_older, end, records


def _read_chat_tail_page(log_path: Path, *, limit: int) -> tuple[list[dict[str, Any]], int, int, bool]:
    events, before_byte, after_byte, has_older, _activity = _read_chat_tail_page_with_activity(log_path, limit=limit)
    return events, before_byte, after_byte, has_older


def _read_chat_tail_page_with_activity(log_path: Path, *, limit: int) -> tuple[list[dict[str, Any]], int, int, bool, ActivityPeek | None]:
    """Read a recent transcript page without replaying the whole log.

    The tail is bounded to the same 8 MiB scale used by the session-list
    scanner.  A cache entry is valid only for one ``(path, size, mtime_ns,
    limit)`` identity, so unchanged reopen/resume requests avoid reparsing and
    appends naturally read only the new file identity. Activity is scanned from
    the very same positioned records and cached with the page, never re-read.
    """
    stat = log_path.stat()
    key = (str(log_path), int(stat.st_size), int(getattr(stat, "st_mtime_ns", 0)), max(0, int(limit)))
    with _TAIL_PAGE_CACHE_LOCK:
        cached = _TAIL_PAGE_CACHE.get(key)
        if cached is not None:
            events, before_byte, after_byte, has_older, activity = cached
            return [dict(event) for event in events], before_byte, after_byte, has_older, activity.copy() if activity is not None else None

    result = _read_chat_page_reverse(log_path, limit=limit, before_byte=None, skip_events=0)
    events, before_byte, has_older, after_byte, records = result
    _relevant, activity = scan_window_activity(record.obj for record in records)
    frozen = ([dict(event) for event in events], before_byte, after_byte, has_older, activity)
    with _TAIL_PAGE_CACHE_LOCK:
        _TAIL_PAGE_CACHE[key] = frozen
        _TAIL_PAGE_CACHE_ORDER.append(key)
        while len(_TAIL_PAGE_CACHE_ORDER) > _TAIL_PAGE_CACHE_MAX_ENTRIES:
            old_key = _TAIL_PAGE_CACHE_ORDER.pop(0)
            _TAIL_PAGE_CACHE.pop(old_key, None)
    return [dict(event) for event in events], before_byte, after_byte, has_older, activity.copy() if activity is not None else None


def _preceding_codex_checkpoint(log_path: Path, before_byte: int) -> JsonlRecord | None:
    """Resolve only a split Codex notification/checkpoint pair, bounded to 64 KiB."""
    lower_bound = max(0, before_byte - 64 * 1024)
    for record in _iter_jsonl_records_reverse(log_path, before=before_byte):
        # Bound intervening records, not the checkpoint's summary size: the
        # immediately preceding checkpoint can itself be larger than 64 KiB.
        if record.end <= lower_bound:
            break
        if _single_chat_event(record.obj) is not None:
            return record if codex_compaction_source(record.obj) == "checkpoint" else None
    return None


def _extract_positioned_chat_events(
    records: list[JsonlRecord],
    *,
    initial_cc_pending_tool_ids: set[str] | None = None,
    prior_user_byte: int | None = None,
    prior_turn_has_assistant: bool = False,
    log_path: Path | None = None,
) -> list[dict[str, Any]]:
    # If a read boundary splits Codex's checkpoint/notification pair, canonicalize
    # to the checkpoint's position/ID. A live client has already seen that ID;
    # a tail/history page instead starts at that checkpoint. Pi never takes this
    # look-behind path, and no enrichment adds reads to its hot tail.
    projected_rows: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    cc_pending_tool_ids = set(initial_cc_pending_tool_ids or set())
    for record in records:
        event = _single_chat_event(record.obj, cc_pending_tool_ids=cc_pending_tool_ids)
        if event is not None:
            event = _with_chat_position(event, before_byte=record.start)
        projected_rows.append((record.obj, event))
    first_visible = next((obj for obj, event in projected_rows if event is not None), None)
    if log_path is not None and first_visible is not None and codex_compaction_source(first_visible) == "notification":
        prior = _preceding_codex_checkpoint(log_path, records[0].start)
        if prior is not None:
            records = [prior, *records]
            prior_event = _with_chat_position(_single_chat_event(prior.obj), before_byte=prior.start)
            projected_rows.insert(0, (prior.obj, prior_event))
    events = _dedupe_assistant_chat_events(enrich_compaction_events(projected_rows))
    events = _inject_no_response_events(
        records,
        events,
        prior_user_byte=prior_user_byte,
        prior_turn_has_assistant=prior_turn_has_assistant,
    )
    return events


def _read_chat_history_page(log_path: Path, *, before_byte: int, limit: int) -> tuple[list[dict[str, Any]], int, bool]:
    events, next_before, has_older, _after_byte, _records = _read_chat_page_reverse(
        log_path,
        limit=limit,
        before_byte=before_byte,
        skip_events=0,
    )
    return events, next_before, has_older


def _record_produces_visible_assistant(record: JsonlRecord) -> bool:
    """True if ``_single_chat_event`` projects this row as a visible assistant
    event. Used only to compute prior-window turn visibility so a split
    user/close does not false-inject a no-response row when the assistant
    answer already appeared before the live-delta / history window.
    """
    event = _single_chat_event(record.obj)
    return event is not None and event.get("role") == "assistant"


def _codex_prior_open_turn_context(
    log_path: Path,
    before_byte: int,
    *,
    max_scan_bytes: int = 2 * 1024 * 1024,
) -> tuple[int | None, bool]:
    """Describe the open Codex user turn at ``before_byte`` (the byte just
    before a forward live-delta or paginated history window).

    Returns ``(user_byte, has_visible_assistant)`` where ``user_byte`` is the
    byte offset of the most recent Codex ``event_msg`` ``user_message`` before
    ``before_byte`` that has not yet been closed by a ``task_complete`` /
    ``turn_complete`` (or ``None`` if no user turn is open), and
    ``has_visible_assistant`` reports whether a visible assistant event was
    produced between that user_message and ``before_byte``.

    The scan is bounded and stops at the first user_message or close
    encountered (newest-first). Only Codex ``event_msg`` user/close rows bound
    the scan, so Pi (``message`` rows) and Claude Code (``user`` / ``assistant``
    rows) sessions naturally yield ``(None, False)`` and never trigger Codex
    no-response logic.
    """
    if before_byte <= 0:
        return None, False
    lower_bound = max(0, before_byte - int(max_scan_bytes))
    collected: list[JsonlRecord] = []
    boundary_kind: str | None = None
    boundary_user_byte: int | None = None
    for record in _iter_jsonl_records_reverse(log_path, before=before_byte):
        if record.start < lower_bound:
            boundary_kind = None
            break
        obj = record.obj
        if obj.get("type") == "event_msg":
            payload = obj.get("payload")
            pt = payload.get("type") if isinstance(payload, dict) else None
            if pt == "user_message":
                if isinstance(payload.get("message"), str) and payload["message"].strip():
                    boundary_kind = "user"
                    boundary_user_byte = record.start
                else:
                    boundary_kind = "empty_user"
                break
            if pt == "item_completed":
                user_text = _codex_user_item_text(obj)
                if user_text is not None:
                    if user_text.strip():
                        boundary_kind = "user"
                        boundary_user_byte = record.start
                    else:
                        boundary_kind = "empty_user"
                    break
            if pt in ("task_complete", "turn_complete"):
                boundary_kind = "close"
                break
        collected.append(record)
    if boundary_kind != "user":
        return None, False
    assert boundary_user_byte is not None
    has_visible = any(_record_produces_visible_assistant(r) for r in collected)
    return boundary_user_byte, has_visible


def _cc_prior_open_turn_context(
    log_path: Path,
    before_byte: int,
    *,
    max_scan_bytes: int = 2 * 1024 * 1024,
) -> tuple[int | None, bool]:
    """Describe the open Claude Code user turn at ``before_byte``.

    Claude Code turns can close in a later live delta with ``system`` rows. The
    scan mirrors the Codex prior-turn context but uses CC's user and close row
    shapes: a human ``user`` row opens a turn, ``system/turn_duration`` and a
    terminal ``system/api_error`` close it, and visible assistant transcript
    events between the user and the window suppress synthetic no-response.
    """
    if before_byte <= 0:
        return None, False
    lower_bound = max(0, before_byte - int(max_scan_bytes))
    collected: list[JsonlRecord] = []
    boundary_kind: str | None = None
    boundary_user_byte: int | None = None
    for record in _iter_jsonl_records_reverse(log_path, before=before_byte):
        if record.start < lower_bound:
            boundary_kind = None
            break
        obj = record.obj
        typ = obj.get("type")
        if typ == "user":
            if cc_user_text(obj):
                boundary_kind = "user"
                boundary_user_byte = record.start
            elif cc_message_role(obj) == "toolResult":
                collected.append(record)
                continue
            else:
                boundary_kind = "empty_user"
            break
        if typ == "system" and (cc_is_turn_end(obj) or cc_system_api_error_is_terminal(obj)):
            boundary_kind = "close"
            break
        collected.append(record)
    if boundary_kind != "user":
        return None, False
    assert boundary_user_byte is not None
    has_visible = any(_record_produces_visible_assistant(r) for r in collected)
    return boundary_user_byte, has_visible


def _prior_open_turn_context(log_path: Path, before_byte: int) -> tuple[int | None, bool]:
    codex_context = _codex_prior_open_turn_context(log_path, before_byte)
    if codex_context[0] is not None:
        return codex_context
    return _cc_prior_open_turn_context(log_path, before_byte)


def _read_chat_live_delta(
    log_path: Path,
    *,
    after_byte: int,
    max_bytes: int = 2 * 1024 * 1024,
) -> tuple[list[dict[str, Any]], int, dict[str, int], dict[str, bool], dict[str, Any], dict[str, Any] | None]:
    records, next_after = _read_jsonl_records_from_offset(log_path, after_byte, max_bytes=max_bytes)
    initial_pending = (
        _cc_pending_tool_ids_before(log_path, after_byte)
        if records and after_byte > 0 and _records_contain_claude_code_rows(records)
        else set()
    )
    prior_user_byte, prior_turn_has_assistant = (
        _prior_open_turn_context(log_path, after_byte) if records and after_byte > 0 else (None, False)
    )
    events = _extract_positioned_chat_events(
        records,
        initial_cc_pending_tool_ids=initial_pending,
        prior_user_byte=prior_user_byte,
        prior_turn_has_assistant=prior_turn_has_assistant,
        log_path=log_path,
    )
    objs = [record.obj for record in records]
    _events, meta, flags, diag = _extract_chat_events(objs, initial_cc_pending_tool_ids=initial_pending)
    token_update = _extract_token_update(objs)
    return events, next_after, meta, flags, diag, token_update










def _read_chat_tail_snapshot(
    log_path: Path,
    *,
    min_events: int,
    initial_scan_bytes: int,
    max_scan_bytes: int,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, int, bool, int]:
    size = int(log_path.stat().st_size)
    scan = min(max(256 * 1024, int(initial_scan_bytes)), int(max_scan_bytes))
    if scan <= 0:
        return [], None, 0, True, size

    best_events: list[dict[str, Any]] = []
    best_token: dict[str, Any] | None = None
    while True:
        objs = _read_jsonl_tail(log_path, scan)
        events, _meta, _flags, _diag = _extract_chat_events(objs)
        best_events = events
        tok = _extract_token_update(objs)
        if tok is not None:
            best_token = tok
        if len(events) >= min_events or scan >= max_scan_bytes:
            break
        next_scan = min(scan * 2, max_scan_bytes)
        if next_scan <= scan:
            break
        scan = next_scan

    scan_complete = (size <= scan)
    return best_events, best_token, scan, scan_complete, size


def _read_chat_events_from_tail(
    log_path: Path,
    min_events: int = 120,
    max_scan_bytes: int = 128 * 1024 * 1024,
) -> list[dict[str, Any]]:
    events, _token, _scan_bytes, _scan_complete, _size = _read_chat_tail_snapshot(
        log_path,
        min_events=min_events,
        initial_scan_bytes=min(256 * 1024, max_scan_bytes),
        max_scan_bytes=max_scan_bytes,
    )
    return events
