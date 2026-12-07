"""Persist generation-local read horizons for a backend transcript."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from threading import RLock
import time
from typing import Any, Iterable

from .util import atomic_write_json, load_json_file

_EPOCH_KEY = "_epoch"


@dataclass(frozen=True)
class ReadHorizon:
    """Offsets only apply to this file; baseline seeds replay reconstruction."""

    log_path: str
    dev: int
    ino: int
    read_off: int
    baseline_off: int | None = None

    @property
    def generation(self) -> tuple[str, int, int]:
        return self.log_path, self.dev, self.ino

    @classmethod
    def from_json(cls, value: Any) -> ReadHorizon | None:
        if not isinstance(value, dict):
            return None
        path = value.get("log_path")
        dev, ino, off = (value.get(name) for name in ("dev", "ino", "read_off"))
        baseline = value.get("baseline_off")
        valid_offset = lambda number: type(number) is int and number >= 0
        if not isinstance(path, str) or not path or not all(map(valid_offset, (dev, ino, off))):
            return None
        if baseline is not None and (not valid_offset(baseline) or baseline > off):
            return None
        return cls(path, dev, ino, off, baseline)


def transcript_key(agent_backend: str, thread_id: str) -> str | None:
    backend = str(agent_backend or "").strip()
    thread = str(thread_id or "").strip()
    return f"{backend}:{thread}" if backend and thread else None


class UnreadStore:
    """One introduction cutoff and independent horizons for each log file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = RLock()
        self._horizons: dict[str, dict[str, ReadHorizon]] = {}
        raw = load_json_file(path, default={})
        if not isinstance(raw, dict):
            raise ValueError("invalid session_unread.json (expected object)")
        epoch = raw.pop(_EPOCH_KEY, None)
        self._epoch = float(epoch) if type(epoch) in (int, float) and epoch > 0 else None
        for key, value in raw.items():
            # Accept the old single-generation object. Dormant string event
            # IDs have no file identity or position and are not horizons.
            for row in value if isinstance(value, list) else [value]:
                horizon = ReadHorizon.from_json(row)
                if horizon is not None:
                    self._horizons.setdefault(key, {})[horizon.log_path] = horizon

    def epoch(self) -> float:
        """Create the introduction cutoff once, including across restarts."""
        with self._lock:
            if self._epoch is None:
                self._epoch = time.time()
                self._save()
            return self._epoch

    def horizons(self, key: str) -> tuple[ReadHorizon, ...]:
        with self._lock:
            return tuple(self._horizons.get(key, {}).values())

    def write(self, key: str, *horizons: ReadHorizon) -> None:
        """Persist a whole read-through atomically across prior/current files."""
        if not horizons:
            return
        with self._lock:
            paths = self._horizons.setdefault(key, {})
            paths.update((horizon.log_path, horizon) for horizon in horizons)
            self._save()

    def _save(self) -> None:
        out = {key: [asdict(horizon) for horizon in paths.values()] for key, paths in self._horizons.items()}
        if self._epoch is not None:
            out[_EPOCH_KEY] = self._epoch
        atomic_write_json(self.path, out)
