from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from ..app_dir_runtime import resolve_default_app_dir
from .base import AgentBackend


class OarBackend(AgentBackend):
    """Reserved adapter; the OAR host and transcript implementation come later."""

    def home(self, env: dict[str, str] | None = None) -> Path:
        return resolve_default_app_dir(legacy_warned=False).app_dir / "oar"

    def chat_event_from_log_row(self, obj: Mapping[str, Any], *, cc_pending_tool_ids: set[str] | None = None) -> dict[str, Any] | None:
        body = obj.get("body")
        if not isinstance(body, dict):
            return None
        kind = body.get("kind")
        if kind in ("compaction_start", "compaction_end"):
            event = {"role": "system", "kind": "compaction"}
            if isinstance(obj.get("seq"), int):
                event["message_id"] = f"compaction:oar-{obj['seq']}"
        elif kind in ("text_delta", "user_message"):
            text = body.get("text" if kind == "text_delta" else "input")
            if not isinstance(text, str) or not text:
                return None
            event = {"role": "assistant" if kind == "text_delta" else "user", "text": text}
            if kind == "text_delta" and isinstance(obj.get("seq"), int):
                event["message_id"] = f"oar-{obj['seq']}"
        else:
            return None
        if isinstance(obj.get("ts"), (int, float)):
            event["ts"] = obj["ts"]
        return event
