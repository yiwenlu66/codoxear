"""Persisted read horizons for completed-reply unread counts.

Read state belongs to a **transcript**, never to a broker registry session. A
resume or a registry-id replacement continues the same backend transcript and
must keep the acknowledgement it already has; Pi's ``/new`` (and any other
transcript replacement) names a new transcript that must not inherit the old
one's read state. The key is therefore ``(agent backend, backend thread id)``.

The stored value is a **byte horizon**: the newest log record the reader is
acknowledged to have seen. A byte offset only means something inside one file
generation, so an entry also records the log path plus ``st_dev``/``st_ino``.
A different generation (rewritten file, different rollout file) is a new epoch
and reads as "no horizon"; offsets are never compared across generations.

``read_off`` advances monotonically *within* one generation. Concurrent
clients acknowledging different horizons can only raise it, which is the whole
conflict rule: the reading device that got furthest wins, and no client can
ever move it backwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import RLock
import time
from typing import Any

from .util import atomic_write_json
from .util import load_json_file

# Reserved entry: the one-time feature-introduction cutoff. Transcripts whose
# first record predates it have their existing history baselined as read;
# transcripts created after it are new activity and count from their start.
_EPOCH_KEY = "_epoch"


@dataclass(frozen=True)
class ReadHorizon:
    """One transcript's acknowledged log horizon inside one file generation."""

    log_path: str
    dev: int
    ino: int
    read_off: int

    def matches(self, log_path: Path) -> bool:
        return self.log_path == str(log_path) and self.dev >= 0 and self.ino >= 0


def transcript_key(agent_backend: str, thread_id: str) -> str | None:
    """Stable read-state key for one transcript, or None when unidentified."""
    backend = str(agent_backend or "").strip()
    thread = str(thread_id or "").strip()
    if not backend or not thread:
        return None
    return f"{backend}:{thread}"


class UnreadStore:
    """Persistent per-transcript read horizon (``session_unread.json``)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = RLock()
        self._horizons: dict[str, ReadHorizon] = {}
        self._epoch: float | None = None
        self.load()

    def load(self) -> None:
        raw = load_json_file(self.path, default={})
        if not isinstance(raw, dict):
            raise ValueError("invalid session_unread.json (expected object)")
        epochs = [value for key, value in raw.items() if key == _EPOCH_KEY and isinstance(value, (int, float)) and not isinstance(value, bool)]
        self._epoch = float(epochs[0]) if epochs and float(epochs[0]) > 0 else None
        horizons: dict[str, ReadHorizon] = {}
        for key, value in raw.items():
            if not isinstance(key, str) or not key.strip():
                continue
            # The dormant pre-feature shape was ``session id -> event id``
            # strings. It carried no log generation and no acknowledged byte,
            # so it cannot be honored; ignoring it re-establishes the historical
            # baseline (everything already written is read) on first observation.
            if not isinstance(value, dict):
                continue
            log_path = value.get("log_path")
            dev = value.get("dev")
            ino = value.get("ino")
            read_off = value.get("read_off")
            if not isinstance(log_path, str) or not log_path:
                continue
            for number in (dev, ino, read_off):
                if isinstance(number, bool) or not isinstance(number, int) or number < 0:
                    break
            else:
                horizons[key] = ReadHorizon(log_path=log_path, dev=dev, ino=ino, read_off=read_off)
        self._horizons = horizons

    def epoch(self) -> float:
        """The feature-introduction cutoff, created once and then persisted.

        Absent means this store predates the unread feature (or is new): the
        moment of first use is the introduction, so everything already written
        baselines as read. It never moves afterwards, including across server
        restarts, which is what keeps the rule "history at introduction is
        read" from becoming "history at every first observation is read".
        """
        with self._lock:
            if self._epoch is not None:
                return self._epoch
            self._epoch = time.time()
            atomic_write_json(self.path, self._serialize())
            return self._epoch

    def set_epoch(self, ts: float) -> None:
        with self._lock:
            self._epoch = float(ts)
            atomic_write_json(self.path, self._serialize())

    def horizon(self, key: str) -> ReadHorizon | None:
        with self._lock:
            return self._horizons.get(str(key))

    def write(self, key: str, horizon: ReadHorizon) -> None:
        """Persist one transcript's horizon unconditionally.

        Monotonicity is owned by the caller (``UnreadLogIndex.acknowledge``),
        which is the only place that knows the transcript's current file
        generation. Keeping one unconditional writer here means there is no
        second, silently-refusing update path to reason about.
        """
        k = str(key or "").strip()
        if not k or horizon.read_off < 0:
            raise ValueError("key and read_off are required")
        with self._lock:
            self._horizons[k] = horizon
            atomic_write_json(self.path, self._serialize())

    def clear(self, key: str) -> bool:
        with self._lock:
            if self._horizons.pop(str(key), None) is None:
                return False
            atomic_write_json(self.path, self._serialize())
            return True

    def snapshot(self) -> dict[str, ReadHorizon]:
        with self._lock:
            return dict(self._horizons)

    def _serialize(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self._epoch is not None:
            out[_EPOCH_KEY] = self._epoch
        for key, h in self._horizons.items():
            out[key] = {"log_path": h.log_path, "dev": h.dev, "ino": h.ino, "read_off": h.read_off}
        return out
