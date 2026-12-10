"""Server-owned rest windows, deliberate bypasses, and morning activity digest."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time as local_time, timedelta
from pathlib import Path
import math
import re
import threading
import time
from typing import Any

from .json_state import atomic_write_json, load_json_file


@dataclass(frozen=True)
class RestConfig:
    window: str = ""
    warn_minutes: int = 30
    unlock_delay_seconds: int = 180

    def __post_init__(self) -> None:
        if self.window:
            if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]-(?:[01][0-9]|2[0-3]):[0-5][0-9]", self.window):
                raise ValueError("CODOXEAR_REST_WINDOW must be HH:MM-HH:MM")
            if self.window[:5] == self.window[6:]:
                raise ValueError("CODOXEAR_REST_WINDOW start and end must differ")
        if self.warn_minutes < 30:
            raise ValueError("CODOXEAR_REST_WARN_MINUTES must be at least 30")
        if self.unlock_delay_seconds < 1:
            raise ValueError("CODOXEAR_REST_UNLOCK_DELAY_SECONDS must be at least 1")

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> RestConfig:
        window = env.get("CODOXEAR_REST_WINDOW", "").strip()
        return cls(
            window="00:00-07:00" if window == "default" else window,
            warn_minutes=int(env.get("CODOXEAR_REST_WARN_MINUTES", "30")),
            unlock_delay_seconds=int(env.get("CODOXEAR_REST_UNLOCK_DELAY_SECONDS", "180")),
        )

    def instance(self, day: date) -> dict[str, int]:
        start_clock = local_time.fromisoformat(self.window[:5])
        end_clock = local_time.fromisoformat(self.window[6:])
        end_day = day + timedelta(days=int(end_clock < start_clock))
        return {
            "start_ts": int(time.mktime(datetime.combine(day, start_clock).timetuple())),
            "end_ts": int(time.mktime(datetime.combine(end_day, end_clock).timetuple())),
        }

    def windows(self, now: float) -> list[dict[str, int]]:
        today = datetime.fromtimestamp(now).date()
        # Yesterday can still be current for a wrapping window. Two days ago
        # supplies the last ended window even before today's wrapping end.
        return [self.instance(today + timedelta(days=i)) for i in range(-2, 10)]


class RestConflict(Exception):
    def __init__(self, error: str, rest: dict[str, Any]) -> None:
        super().__init__(error)
        self.rest = rest


class RestMode:
    def __init__(self, *, app_dir: Path, config: RestConfig, clock: Callable[[], float] = time.time) -> None:
        self.config = config
        self._clock = clock
        self._path = Path(app_dir) / "rest_mode.json"
        self._lock = threading.RLock()
        self._data = load_json_file(self._path, {}) if config.window else {}
        self._data.setdefault("unlocks", {})
        self._data.setdefault("request", None)
        self._data.setdefault("ledger", [])
        self._data.setdefault("dismissed", [])
        if config.window:
            with self._lock:
                state = self._observe()
                if state["phase"] == "closed":
                    self._record("server_start", state)
                    self._save()

    def _save(self) -> None:
        atomic_write_json(self._path, self._data)

    def _record(self, kind: str, state: dict[str, Any], *, reason: str | None = None) -> None:
        window = state["current"] or state["next"]
        row = {"ts": state["now"], "kind": kind, "window_start": window["start_ts"]}
        if reason is not None:
            row["reason"] = reason
        self._data["ledger"] = (self._data["ledger"] + [row])[-200:]

    def _state_at(self, now: float) -> dict[str, Any]:
        if not self.config.window:
            return {"enabled": False, "phase": "off"}
        windows = self.config.windows(now)
        current = next((w for w in windows if w["start_ts"] <= now < w["end_ts"]), None)
        next_window = next(w for w in windows if w["start_ts"] > now)
        unlock = self._data["unlocks"].get(str(current["start_ts"])) if current else None
        if current:
            phase = "unlocked" if unlock else "closed"
        else:
            phase = "wind_down" if now >= next_window["start_ts"] - self.config.warn_minutes * 60 else "open"
        request = self._data["request"]
        valid_request = None
        if current and not unlock and request and request["window_start"] == current["start_ts"]:
            ready_at = request["requested_at"] + self.config.unlock_delay_seconds
            if now < ready_at + 600:
                valid_request = {"requested_at": request["requested_at"], "ready_at": ready_at, "expires_at": ready_at + 600}
        return {
            "enabled": True, "phase": phase, "now": now,
            "window": self.config.window, "warn_minutes": self.config.warn_minutes,
            "unlock_delay_seconds": self.config.unlock_delay_seconds,
            "current": current, "next": next_window,
            "upcoming": [[w["start_ts"], w["end_ts"]] for w in windows
                         if w == current or now < w["start_ts"] <= now + 8 * 86400],
            "unlock": dict(unlock) if unlock else None, "request": valid_request,
        }

    def _observe(self) -> dict[str, Any]:
        state = self._state_at(float(self._clock()))
        if not state["enabled"]:
            return state
        now = state["now"]
        dirty = False
        first_enabled = self._data.get("first_enabled_ts")
        if not isinstance(first_enabled, (int, float)) or isinstance(first_enabled, bool) or not math.isfinite(first_enabled):
            self._data["first_enabled_ts"] = now
            dirty = True
        previous = self._data.get("last_seen_ts")
        if previous is not None and now < previous - 120:
            self._record("clock_back", state)
            dirty = True
        # One checkpoint per wall-clock second, not per SSE/voice poll.
        if previous is None or int(now) != int(previous):
            self._data["last_seen_ts"] = now
            dirty = True
        if dirty:
            self._save()
        return state

    def state(self) -> dict[str, Any]:
        with self._lock:
            return self._observe()

    def closed(self) -> bool:
        return self.state()["phase"] == "closed"

    def request_unlock(self) -> dict[str, Any]:
        with self._lock:
            state = self._observe()
            if state["phase"] != "closed":
                raise RestConflict("not_closed", state)
            if state["request"] is not None:
                return state
            self._data["request"] = {"window_start": state["current"]["start_ts"], "requested_at": state["now"]}
            self._record("unlock_request", state)
            self._save()
            return self._state_at(state["now"])

    def unlock(self, reason: Any) -> dict[str, Any]:
        with self._lock:
            state = self._observe()
            error = None
            request = self._data["request"]
            if state["phase"] != "closed":
                error = "not_closed"
            elif not request or request["window_start"] != state["current"]["start_ts"]:
                error = "no_request"
            elif state["now"] >= request["requested_at"] + self.config.unlock_delay_seconds + 600:
                error = "expired"
            elif state["now"] < request["requested_at"] + self.config.unlock_delay_seconds:
                error = "not_ready"
            elif not isinstance(reason, str) or len(reason.strip()) < 3:
                error = "reason_required"
            if error:
                raise RestConflict(error, state)
            reason = reason.strip()
            self._data["unlocks"][str(state["current"]["start_ts"])] = {"unlocked_at": state["now"], "reason": reason}
            self._data["request"] = None
            self._record("unlock", state, reason=reason)
            self._save()
            return self._state_at(state["now"])

    def rearm(self) -> dict[str, Any]:
        with self._lock:
            state = self._observe()
            if state["phase"] != "unlocked":
                raise RestConflict("not_unlocked", state)
            del self._data["unlocks"][str(state["current"]["start_ts"])]
            self._data["request"] = None
            self._record("rearm", state)
            self._save()
            return self._state_at(state["now"])

    def digest(self, list_sessions: Callable[[], list[dict[str, Any]]]) -> dict[str, Any]:
        with self._lock:
            state = self._observe()
            result: dict[str, Any] = {"show": False, "window": None, "ledger": [], "sessions": []}
            if not state["enabled"]:
                return result
            window = max((w for w in self.config.windows(state["now"]) if w["end_ts"] <= state["now"]), key=lambda w: w["end_ts"])
            result["window"] = window
            # Rest endpoints are exempt from the gate; never expose session
            # activity through the digest while access is closed or bypassed,
            # or for a window that ended before rest mode was ever enabled.
            if state["phase"] not in {"open", "wind_down"} or window["end_ts"] <= self._data["first_enabled_ts"]:
                return result
            result["show"] = window["start_ts"] not in self._data["dismissed"]
            result["ledger"] = [dict(row) for row in self._data["ledger"]
                                if window["start_ts"] - self.config.warn_minutes * 60 <= row["ts"] <= window["end_ts"]]
        rows = [r for r in list_sessions() if not r.get("external") and r.get("updated_ts", 0) >= window["start_ts"]]
        for row in sorted(rows, key=lambda r: r["updated_ts"], reverse=True):
            result["sessions"].append({
                "session_id": row["session_id"], "display_name": row["display_name"],
                "agent_backend": row["agent_backend"],
                "state": "running" if row.get("busy") else "waiting" if row.get("unread_count", 0) > 0 else "idle",
                "updated_ts": row["updated_ts"], "unread_count": row.get("unread_count", 0),
                "queue_len": row.get("queue_len", 0),
            })
        return result

    def dismiss_digest(self, window_start: int) -> None:
        with self._lock:
            self._observe()
            if window_start not in self._data["dismissed"]:
                self._data["dismissed"].append(window_start)
                self._save()
