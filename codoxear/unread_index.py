"""Append-only index of canonical completed assistant replies by transcript."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from os import stat_result
from pathlib import Path
from threading import RLock
from typing import Any, Iterable

from .agent_backend import get_agent_backend
from .pi_log import pi_assistant_error_text
from .rollout_chat_events import _chat_assistant_dedupe_key, _single_chat_event
from .rollout_events import _event_ts
from .rollout_jsonl import JsonlRecord, _committed_jsonl_boundary, _iter_jsonl_records_reverse, _read_jsonl_records_from_offset
from .rollout_log import _cc_pending_tool_ids_before
from .subagent_events import is_subagent_event_id
from .transcript_search import session_log_paths_for_search
from .unread_store import ReadHorizon, UnreadStore, transcript_key

SCAN_CHUNK_BYTES = 256 * 1024
SCAN_CHUNKS_PER_ADVANCE = 4


def _reply_identity(row: dict[str, Any], event: dict[str, Any]) -> tuple[str, ...] | None:
    """Only replay evidence crosses files: a native ID, or stamped text.

    Pi persists an entry id, CC a UUID, and Codex can carry a response item
    id. Legacy rows with no native id need both original timestamp and text;
    if there is no timestamp either, there is no evidence to merge them.
    """
    payload = row.get("payload")
    if row.get("type") == "message":
        native = row.get("id")
    elif row.get("type") == "assistant":
        native = row.get("uuid")
    elif isinstance(payload, dict):
        native = payload.get("id") or payload.get("message_id")
    else:
        native = None
    if isinstance(native, str) and native:
        return "native", native
    ts = event.get("ts")
    text = event.get("text")
    if isinstance(ts, (int, float)) and isinstance(text, str):
        return "stamped", float(ts).hex(), sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()
    return None


@dataclass
class CompletedReply:
    end: int
    identities: set[tuple[str, ...]] = field(default_factory=set)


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
    baseline_off: int
    replies: list[CompletedReply] = field(default_factory=list)
    cc_pending: set[str] = field(default_factory=set)
    last_assistant_key: tuple[str, str] | None = None
    partial_size: int | None = None
    last_reply: CompletedReply | None = None

    @property
    def generation(self) -> tuple[str, int, int]:
        return str(self.log_path), self.dev, self.ino

    def horizon(self, offset: int) -> ReadHorizon:
        return ReadHorizon(*self.generation, offset, self.baseline_off)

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

    def consume(self, records: Iterable[JsonlRecord], *, replay_aware: bool) -> bool:
        changed = False
        for record in records:
            try:
                event = _single_chat_event(record.obj, cc_pending_tool_ids=self.cc_pending)
            except (TypeError, ValueError):
                continue  # One malformed backend record is not a listing failure.
            if not event:
                continue
            role = event.get("role")
            canonical = self.assistant_context(event)
            if role == "user":
                self.last_reply = None
            if role != "assistant" or is_subagent_event_id(event.get("message_id")):
                continue
            # Pi preserves partial text on failed turns; it is not a result.
            if event.get("message_class") != "final_response" or pi_assistant_error_text(record.obj) is not None:
                self.last_reply = None
                continue
            if canonical:
                self.last_reply = None
                if replay_aware or record.end > self.read_off:
                    reply = CompletedReply(record.end)
                    self.last_reply = reply
                    self.replies.append(reply)
                    changed = True
            if replay_aware and self.last_reply is not None:
                # Codex may replay one transport copy of a final. The canonical
                # reply owns the native/stamped identities of all its copies.
                identity = _reply_identity(record.obj, event)
                if identity is not None and identity not in self.last_reply.identities:
                    self.last_reply.identities.add(identity)
                    changed = True
        return changed

    def restore_context(self, *, agent_backend: str) -> None:
        """Seed the preceding assistant key and CC's current pending tools.

        Stop at the previous user/assistant, not a fixed byte lookbehind: a
        Codex transport duplicate can straddle a horizon after a huge row.
        """
        needs_pending_tools = get_agent_backend(agent_backend).capabilities.requires_pending_tool_context
        for record in _iter_jsonl_records_reverse(self.log_path, before=self.scan_off):
            try:
                event = _single_chat_event(record.obj)
                if not event:
                    continue
                if event.get("role") == "user":
                    break
                if event.get("role") != "assistant" or is_subagent_event_id(event.get("message_id")):
                    continue
                if needs_pending_tools:
                    before = _cc_pending_tool_ids_before(self.log_path, record.start)
                    event = _single_chat_event(record.obj, cc_pending_tool_ids=before)
                if event:
                    self.assistant_context(event)
                break
            except (TypeError, ValueError):
                continue
        if needs_pending_tools:
            self.cc_pending = _cc_pending_tool_ids_before(self.log_path, self.scan_off)


@dataclass
class TranscriptIndex:
    # In transcript-search order; earlier file extents are sealed at discovery.
    files: dict[Path, UnreadLogIndex]
    extents: dict[Path, int]
    live_path: Path
    session_id: str = ""
    count: int = 0
    dirty: bool = True

    @property
    def replay_aware(self) -> bool:
        return len(self.files) > 1

    def unread_count(self) -> int:
        if not self.dirty:
            return self.count
        # Earlier occurrences are canonical. Keep identities scoped to earlier
        # files, not earlier turns in the same file; identical text is not an ID.
        prior: set[tuple[str, ...]] = set()
        count = 0
        for log in self.files.values():
            for reply in log.replies:
                if reply.end > log.read_off and prior.isdisjoint(reply.identities):
                    count += 1
            for reply in log.replies:
                prior.update(reply.identities)
        self.count = count
        self.dirty = False
        return count


class UnreadRegistry:
    """Serializes append scanning and monotone persistence of read horizons."""

    def __init__(self, store: UnreadStore, *, epoch_ts: float | None = None) -> None:
        self.store = store
        self.epoch_ts = store.epoch() if epoch_ts is None else epoch_ts
        self._lock = RLock()
        self._indexes: dict[str, TranscriptIndex] = {}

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
                transcript = self._get_index(key, agent_backend, thread_id, log_path, stat)
                if session_id:
                    transcript.session_id = session_id
                if log_path == transcript.live_path:
                    transcript.extents[log_path] = stat.st_size
                self._scan(transcript)
            except FileNotFoundError:
                return 0
            return transcript.unread_count()

    def _get_index(self, key: str, backend: str, thread_id: str, path: Path, stat: stat_result) -> TranscriptIndex:
        cached = self._indexes.get(key)
        index = cached.files.get(path) if cached is not None else None
        generation = (str(path), stat.st_dev, stat.st_ino)
        if index is not None and index.generation == generation and max(index.scan_off, index.read_off) <= stat.st_size:
            return cached

        horizons = {h.log_path: h for h in self.store.horizons(key)}
        discovered = session_log_paths_for_search(path, agent_backend=backend, session_id=thread_id)
        # Keep known prior files even when the new binding is in a different
        # backend root. Shared search discovery/order still owns same-root logs.
        paths = dict.fromkeys([*(Path(p) for p in horizons if Path(p) not in discovered), *discovered])
        stats = {}
        for candidate in paths:
            try:
                stats[candidate] = stat if candidate == path else candidate.stat()
            except FileNotFoundError:
                continue
        files: dict[Path, UnreadLogIndex] = {}
        writes: list[ReadHorizon] = []
        multiple = len(stats) > 1
        for candidate, snapshot in stats.items():
            identity = (str(candidate), snapshot.st_dev, snapshot.st_ino)
            horizon = horizons.get(str(candidate))
            prior = cached.files.get(candidate) if cached is not None else None
            same = prior is not None and prior.generation == identity
            truncated = same and max(prior.scan_off, prior.read_off) > snapshot.st_size
            if same and not truncated and cached.replay_aware == multiple:
                files[candidate] = prior
                continue
            valid = not truncated and horizon is not None and horizon.generation == identity and horizon.read_off <= snapshot.st_size
            if valid and horizon.baseline_off is not None:
                baseline = horizon.baseline_off
            else:
                baseline = _baseline_offset(candidate, size=snapshot.st_size, mtime=snapshot.st_mtime, epoch=self.epoch_ts)
            read = horizon.read_off if valid else baseline
            baseline = min(read, baseline)
            opened = UnreadLogIndex(candidate, snapshot.st_dev, snapshot.st_ino, baseline if multiple else read, read, baseline)
            opened.restore_context(agent_backend=backend)
            files[candidate] = opened
            if not valid or horizon.baseline_off is None:
                writes.append(opened.horizon(read))
        self.store.write(key, *writes)
        # A restart can see a still-listed predecessor first. The ordered
        # log set, not the first request after startup, identifies its tail.
        transcript = TranscriptIndex(files, {p: st.st_size for p, st in stats.items()}, next(reversed(files)))
        self._indexes[key] = transcript
        return transcript

    def _scan(self, transcript: TranscriptIndex) -> None:
        chunks = SCAN_CHUNKS_PER_ADVANCE
        for path, log in transcript.files.items():
            size = transcript.extents[path]
            if size == log.partial_size:
                continue
            while log.scan_off < size:
                if chunks == 0:
                    return  # Drain predecessors before projecting replay copies.
                chunks -= 1
                try:
                    records, new_off = _read_jsonl_records_from_offset(path, log.scan_off, max_bytes=SCAN_CHUNK_BYTES, before=size)
                except FileNotFoundError:
                    break
                if new_off <= log.scan_off:
                    log.partial_size = size
                    break
                transcript.dirty |= log.consume(records, replay_aware=transcript.replay_aware)
                log.scan_off = new_off

    def acknowledge(self, *, agent_backend: str, thread_id: str, log_path: Path | None, pos: int, session_id: str = "") -> bool:
        key = transcript_key(agent_backend, thread_id)
        if key is None or log_path is None:
            return False
        with self._lock:
            try:
                stat = log_path.stat()
                if not 0 <= pos <= stat.st_size:
                    return False
                transcript = self._get_index(key, agent_backend, thread_id, log_path, stat)
                if log_path != transcript.live_path:
                    pos = min(pos, transcript.extents[log_path])
                boundary = _committed_jsonl_boundary(log_path, pos)
            except FileNotFoundError:
                return False
            if session_id:
                transcript.session_id = session_id
            updates = []
            for path, log in transcript.files.items():
                if path == log_path:
                    through = boundary
                else:
                    # The cursor names the current file only. Earlier files
                    # belong to its prefix through their sealed binding extent;
                    # no bytes in a successor or past the cursor are read.
                    try:
                        through = _committed_jsonl_boundary(path, transcript.extents[path])
                    except FileNotFoundError:
                        continue
                if through > log.read_off:
                    updates.append((log, through))
                if path == log_path:
                    break
            if not updates:
                return False
            self.store.write(key, *(log.horizon(through) for log, through in updates))
            for log, through in updates:
                log.read_off = through
                if not transcript.replay_aware:
                    log.replies = [reply for reply in log.replies if reply.end > through]
            transcript.dirty = True
            return True

    def forget_session(self, session_id: str) -> None:
        """Evict scan state, not the durable horizons of a resumable log."""
        with self._lock:
            for key in [key for key, index in self._indexes.items() if index.session_id == session_id]:
                del self._indexes[key]
