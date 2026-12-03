from __future__ import annotations

from dataclasses import dataclass, field
import time
import threading
from typing import Any, Callable


@dataclass(frozen=True)
class SessionReviewCommentsCoordinator:
    lock: Any
    sessions: Callable[[], Any]
    review_comments: Callable[[], Any]
    review_comment_store: Callable[[], Any]
    save_review_comments: Callable[[], None]
    now: Callable[[], float] = time.time
    _write_lock: Any = field(default_factory=threading.Lock, compare=False, repr=False)

    def review_comments_get(self, session_id: str) -> dict[str, Any]:
        with self.lock:
            if session_id not in self.sessions():
                raise KeyError("unknown session")
            return self.review_comment_store().public_state(self.review_comments(), session_id)

    def review_comments_apply(self, session_id: str, ops: Any) -> dict[str, Any]:
        with self._write_lock:
            with self.lock:
                if session_id not in self.sessions():
                    raise KeyError("unknown session")
                result = self.review_comment_store().apply(self.review_comments(), session_id, ops, now_ts=self.now())
            if ops:
                self.save_review_comments()
            return result
