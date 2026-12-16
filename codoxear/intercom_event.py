from __future__ import annotations

import re
from typing import Any

from .rollout_events import _text_message_id

# Pi and OAR both use this envelope; older senders put the colon inside
# the bold header, while current senders append cwd after the header.
_ENVELOPE = re.compile(r"^\s*\*\*📨 From ([^\n]*?)\*\*([^\n]*)")


def intercom_event(text: str, ts: float | None, *, message_id: str | None = None) -> dict[str, Any]:
    match = _ENVELOPE.match(text)
    source = "Intercom"
    if match:
        source = match.group(1).removesuffix(":").strip() or source
        suffix = match.group(2).strip()
        remainder = text[match.end():].lstrip("\r\n")
        if suffix.startswith(":"):
            suffix = suffix[1:].lstrip()
        elif suffix.startswith("(") and suffix.endswith(")"):
            suffix = ""  # Sender cwd, not message text.
        text = "\n".join(part for part in (suffix, remainder) if part)
        # The bridge inserts a reply-tool instruction between the envelope and
        # body for asks. It is transport guidance, not the sender's message.
        if text.startswith("To reply, use the intercom tool: ") and "\n\n" in text:
            text = text.split("\n\n", 1)[1]
    event: dict[str, Any] = {
        "role": "system", "kind": "intercom", "intercom_source": source,
        "text": text,
        "message_id": message_id or _text_message_id(message_class="intercom", text=text, ts=ts),
    }
    if ts is not None:
        event["ts"] = ts
    return event
