"""Append-only index of canonical completed assistant replies by transcript."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any, Iterable

from .pi_log import pi_assistant_error_text
from .rollout_chat_events import _chat_assistant_dedupe_key, _single_chat_event
from .rollout_events import _event_ts
from .rollout_jsonl import JsonlRecord, _committed_jsonl_boundary, _iter_jsonl_records_reverse, _read_jsonl_records_from_offset
from .rollout_log import _cc_pending_tool_ids_before
from .subagent_events import is_subagent_event_id
from .unread_store import ReadHorizon, UnreadStore, transcript_key

SCAN_CHUNK_BYTES = 256 * 1024
SCAN_CHUNKS_PER_ADVANCE = 4


def _baseline_offset(path: Path, *, size: int, mtime: float, epoch: float) -> int:
    """Locate the boundary between old records and the post-introduction suffix.

    Native logs append timestamped records in order. Walk backward from the
    observed *complete-record* end until the old prefix is reached. The header
    timestamp is not the cutoff: a decades-old header can precede new results.
    An old untouched file needs no parse. Untimestamped rows following the
    boundary stay eligible rather than being silently marked read.
    """
    end = _committed_jsonl_boundary(path, size)
    if mtime <= epoch:
        return end
    for record in _iter_jsonl_records_reverse(path, before=end):
        ts = _event_ts(record.obj)
        if ts is not None and ts <= epoch:
            return record.end
    return 0


@dataclass
class UnreadLogIndex:
    log_path: Path
    dev: int
    ino: int
    scan_off: int
    read_off: int
    pending: list[int] = field(default_factory=list)
    cc_pending: set[str] = field(default_factory=set)
    last_assistant_key: tuple[str, str] | None = None
    session_id: str = ""
    partial_size: int | None = None

    def assistant_context(self, event: dict[str, Any]) -> bool:
        """Carry the transcript's consecutive-assistant dedupe across batches."""
        role = event.get("role")
        if role == "user":
            self.last_assistant_key = None
        if role != "assistant" or is_subagent_event_id(event.get("message_id")):
            return False
        key = _chat_assistant_dedupe_key(event)
        if key is not None and key == self.last_assistant_key:
            return False
        self.last_assistant_key = key
        return True

    def consume(self, records: Iterable[JsonlRecord]) -> None:
        for record in records:
            try:
                event = _single_chat_event(record.obj, cc_pending_tool_ids=self.cc_pending)
            except (TypeError, ValueError):
                # One malformed backend record is not a listing failure.
                continue
            if not event or not self.assistant_context(event):
                continue
            if event.get("message_class") != "final_response" or record.end <= self.read_off:
                continue
            # Pi preserves partial text on failed turns in the transcript.
            # That text is not a completed reply, even when rendered as final.
            if pi_assistant_error_text(record.obj) is None:
                self.pending.append(record.end)

    def restore_context(self, *, agent_backend: str) -> None:
        """Seed the preceding assistant key and CC's current pending tools.

        Stop at the previous user/assistant, not a fixed byte lookbehind: a
        Codex transport duplicate can straddle a horizon after a huge row.
        """
        for record in _iter_jsonl_records_reverse(self.log_path, before=self.scan_off):
            try:
                event = _single_chat_event(record.obj)
                if not event:
                    continue
                if event.get("role") == "user":
                    break
                if event.get("role") != "assistant" or is_subagent_event_id(event.get("message_id")):
                    continue
                if agent_backend == "cc":
                    before = _cc_pending_tool_ids_before(self.log_path, record.start)
                    event = _single_chat_event(record.obj, cc_pending_tool_ids=before)
                if event:
                    self.assistant_context(event)
                break
            except (TypeError, ValueError):
                continue
        if agent_backend == "cc":
            self.cc_pending = _cc_pending_tool_ids_before(self.log_path, self.scan_off)


class UnreadRegistry:
    """Serializes append scanning and monotone persistence of read horizons."""

    def __init__(self, store: UnreadStore, *, epoch_ts: float | None = None) -> None:
        self.store = store
        self.epoch_ts = store.epoch() if epoch_ts is None else epoch_ts
        self._lock = RLock()
        self._indexes: dict[str, UnreadLogIndex] = {}

    def advance_all(self, sessions: Iterable[Any]) -> None:
        for session in sessions:
            session.unread_count = self.advance_session(
                agent_backend=session.agent_backend,
                thread_id=session.thread_id,
                log_path=session.log_path,
                session_id=session.session_id,
            )

    def advance_session(self, *, agent_backend: str, thread_id: str, log_path: Path | None, session_id: str = "") -> int:
        key = transcript_key(agent_backend, thread_id)
        if key is None or log_path is None:
            return 0
        with self._lock:
            try:
                stat = log_path.stat()
                index = self._get_index(key, agent_backend, log_path, stat)
                if session_id:
                    index.session_id = session_id
                self._scan(index, stat.st_size)
            except FileNotFoundError:
                return 0  # The broker has not bound a readable log or just removed it.
            return len(index.pending)

    def _get_index(self, key: str, backend: str, path: Path, stat: Any) -> UnreadLogIndex:
        index = self._indexes.get(key)
        if (index is not None
                and (index.log_path, index.dev, index.ino) == (path, stat.st_dev, stat.st_ino)
                and max(index.scan_off, index.read_off) <= stat.st_size):
            return index
        horizon = self.store.horizon(key)
        truncated = (index is not None and (index.log_path, index.dev, index.ino) == (path, stat.st_dev, stat.st_ino))
        if (not truncated and horizon is not None
                and (horizon.log_path, horizon.dev, horizon.ino) == (str(path), stat.st_dev, stat.st_ino)
                and horizon.read_off <= stat.st_size):
            off = horizon.read_off
        else:
            off = _baseline_offset(path, size=stat.st_size, mtime=stat.st_mtime, epoch=self.epoch_ts)
            self.store.write(key, ReadHorizon(str(path), stat.st_dev, stat.st_ino, off))
        index = UnreadLogIndex(path, stat.st_dev, stat.st_ino, off, off)
        index.restore_context(agent_backend=backend)
        self._indexes[key] = index
        return index

    def _scan(self, index: UnreadLogIndex, size: int) -> None:
        if index.partial_size == size:
            return
        for _ in range(SCAN_CHUNKS_PER_ADVANCE):
            if index.scan_off >= size:
                return
            records, new_off = _read_jsonl_records_from_offset(
                index.log_path, index.scan_off, max_bytes=SCAN_CHUNK_BYTES, before=size,
            )
            if new_off <= index.scan_off:
                index.partial_size = size
                return
            index.consume(records)
            index.scan_off = new_off

    def acknowledge(self, *, agent_backend: str, thread_id: str, log_path: Path | None, pos: int, session_id: str = "") -> bool:
        key = transcript_key(agent_backend, thread_id)
        if key is None or log_path is None:
            return False
        with self._lock:
            try:
                stat = log_path.stat()
                if not 0 <= pos <= stat.st_size:
                    return False
                index = self._get_index(key, agent_backend, log_path, stat)
                boundary = _committed_jsonl_boundary(log_path, pos)
            except FileNotFoundError:
                return False
            if session_id:
                index.session_id = session_id
            if boundary <= index.read_off:
                return False
            self.store.write(key, ReadHorizon(str(log_path), index.dev, index.ino, boundary))
            index.read_off = boundary
            del index.pending[:bisect_left(index.pending, boundary + 1)]
            return True

    def forget_session(self, session_id: str) -> None:
        """Evict scan state, not the durable horizon of a resumable log."""
        with self._lock:
            for key in [key for key, index in self._indexes.items() if index.session_id == session_id]:
                del self._indexes[key]
