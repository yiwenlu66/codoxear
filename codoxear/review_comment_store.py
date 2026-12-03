from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import Any

from .util import atomic_write_json, load_json_file


class ReviewCommentStructureError(Exception):
    """A malformed operation, distinct from a size limit violation."""


_ID = re.compile(r"^[A-Za-z0-9_.:|~-]{1,128}$")
_FIELDS = ("source", "path", "displayPath", "kind", "anchor", "quote", "location", "comment", "createdAt")
_LIMITS = {"comment": 64000, "quote": 64000, "path": 4096, "displayPath": 4096, "location": 512}


def _encoded(value: Any) -> int:
    try:
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise ReviewCommentStructureError("value must be valid JSON") from exc


def _id(value: Any) -> str:
    if not isinstance(value, str):
        raise ReviewCommentStructureError("id must be a string")
    if not _ID.fullmatch(value):
        # A malformed id is a structural fault (400), never a size fault: 413 is
        # reserved for content caps so a rejected request names the real problem.
        raise ReviewCommentStructureError("invalid review comment id")
    return value


def _entry(item: Any, now: float) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ReviewCommentStructureError("item must be an object")
    ident = _id(item.get("id"))
    anchor = item.get("anchor")
    if not isinstance(anchor, dict):
        raise ReviewCommentStructureError("anchor must be an object")
    if _encoded(anchor) > 65536:
        raise ValueError("anchor exceeds 65536 bytes")
    for field, limit in _LIMITS.items():
        value = item.get(field)
        if value is not None and not isinstance(value, str):
            raise ReviewCommentStructureError(f"{field} must be a string or null")
        if isinstance(value, str) and len(value) > limit:
            raise ValueError(f"{field} exceeds {limit} characters")
    result = {key: copy.deepcopy(item.get(key)) for key in _FIELDS}
    result.update(id=ident, updated_ts=now, deleted=False)
    _encoded(result)
    return result


class ReviewCommentStore:
    def __init__(self, path: Path | None):
        self.path = path

    def load(self) -> dict[str, dict[str, Any]]:
        if self.path is None:
            return {}
        raw = load_json_file(self.path, default={})
        sessions = raw.get("sessions", {}) if isinstance(raw, dict) else {}
        if not isinstance(sessions, dict):
            return {}
        result = {}
        for sid, value in sessions.items():
            if not isinstance(sid, str) or not sid.strip() or not isinstance(value, dict):
                continue
            try:
                rev = max(0, int(value.get("rev", 0)))
            except (ValueError, TypeError, OverflowError):
                rev = 0
            items = []
            for item in value.get("items", []) if isinstance(value.get("items"), list) else []:
                try:
                    if not isinstance(item, dict):
                        continue
                    ts = float(item.get("updated_ts", 0))
                    if not math.isfinite(ts):
                        ts = 0.0
                    if item.get("deleted") is True:
                        clean = {"id": _id(item.get("id")), "updated_ts": ts, "deleted": True}
                    else:
                        clean = _entry(item, ts)
                    items.append(clean)
                except (ReviewCommentStructureError, ValueError, TypeError, OverflowError):
                    continue
            result[sid] = {"rev": rev, "items": items}
        return result

    def save(self, records: dict[str, Any]) -> None:
        if self.path is not None:
            atomic_write_json(self.path, {"version": 1, "sessions": records})

    def public_state(self, records: dict[str, Any], session_id: str) -> dict[str, Any]:
        return copy.deepcopy(records.get(session_id, {"rev": 0, "items": []}))

    def rev(self, records: dict[str, Any], session_id: str) -> int:
        return int(self.public_state(records, session_id)["rev"])

    def apply(self, records: dict[str, Any], session_id: str, ops: Any, *, now_ts: float) -> dict[str, Any]:
        if not isinstance(ops, list):
            raise ReviewCommentStructureError("ops must be an array")
        if not ops:
            return self.public_state(records, session_id)
        previous = self.public_state(records, session_id)
        items = {item["id"]: item for item in previous["items"]}
        for op in ops:
            if not isinstance(op, dict):
                raise ReviewCommentStructureError("op must be an object")
            if op.get("op") == "upsert":
                item = _entry(op.get("item"), now_ts)
            elif op.get("op") == "delete":
                item = {"id": _id(op.get("id")), "updated_ts": now_ts, "deleted": True}
            else:
                raise ReviewCommentStructureError("unknown operation")
            items[item["id"]] = item
        if sum(not item.get("deleted") for item in items.values()) > 200:
            raise ValueError("more than 200 live review comments")
        state = {"rev": max(int(now_ts * 1000), previous["rev"] + 1), "items": list(items.values())}
        if _encoded(state) > 1024 * 1024:
            raise ValueError("review comments exceed 1 MiB")
        records[session_id] = state
        return copy.deepcopy(state)
