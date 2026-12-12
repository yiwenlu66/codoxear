from __future__ import annotations

from .pi_log import pi_log_row_is_transcript_excluded

import threading
from pathlib import Path
from typing import Any

from .activity_peek import ActivityPeek, scan_window_activity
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
from .rollout_events import _event_ts
from .rollout_events import _parse_iso8601_to_epoch
from .rollout_events import _strip_oai_mem_citation_tail
from .rollout_events import _text_message_id
from .rollout_chat_events import _chat_assistant_dedupe_key
from .rollout_chat_events import _dedupe_assistant_chat_events
from .rollout_chat_events import _pi_message_keeps_turn_busy
from .rollout_chat_events import _sidebar_conversation_ts
from .rollout_chat_events import _single_chat_event
from .rollout_tokens import _extract_token_observation
from .rollout_tokens import _extract_token_update
from .rollout_tokens import _find_latest_token_update
from .rollout_delivery import _extract_delivery_messages
from .rollout_idle import _analyze_log_chunk
from .rollout_idle import _compute_idle_from_log
from .rollout_idle import _has_assistant_output_text
from .rollout_idle import _last_chat_role_ts_from_tail
from .rollout_idle import _last_conversation_ts_from_tail
from .rollout_chat_batch import _extract_chat_events
from .rollout_compaction import enrich_compaction_events


def _with_chat_position(event: dict[str, Any], *, before_byte: int | None = None) -> dict[str, Any]:
    if before_byte is None:
        return event
    out = dict(event)
    out["_before_byte"] = int(before_byte)
    if out.get("kind") == "compaction":
        # Position is unique even for timestamp-less legacy boundaries.
        out.setdefault("message_id", f"compaction:{before_byte}")
    return out


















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
    events = _extract_positioned_chat_events(records)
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


def _extract_positioned_chat_events(records: list[JsonlRecord]) -> list[dict[str, Any]]:
    projected_rows: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    for record in records:
        event = _single_chat_event(record.obj)
        if event is not None:
            event = _with_chat_position(event, before_byte=record.start)
        projected_rows.append((record.obj, event))
    return _dedupe_assistant_chat_events(enrich_compaction_events(projected_rows))


def _read_chat_history_page(log_path: Path, *, before_byte: int, limit: int) -> tuple[list[dict[str, Any]], int, bool]:
    events, next_before, has_older, _after_byte, _records = _read_chat_page_reverse(
        log_path,
        limit=limit,
        before_byte=before_byte,
        skip_events=0,
    )
    return events, next_before, has_older


def _read_chat_live_delta(
    log_path: Path,
    *,
    after_byte: int,
    max_bytes: int = 2 * 1024 * 1024,
) -> tuple[list[dict[str, Any]], int, dict[str, int], dict[str, bool], dict[str, Any], dict[str, Any] | None]:
    records, next_after = _read_jsonl_records_from_offset(log_path, after_byte, max_bytes=max_bytes)
    events = _extract_positioned_chat_events(records)
    objs = [record.obj for record in records]
    _events, meta, flags, diag = _extract_chat_events(objs)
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
