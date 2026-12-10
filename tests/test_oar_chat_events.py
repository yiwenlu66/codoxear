from codoxear.rollout_chat_events import _single_chat_event
from codoxear.activity_peek import scan_window_activity


def row(kind, **body):
    return {"type": "oar_event", "seq": 12, "ts": 123.0, "body": {"kind": kind, **body}}


def test_oar_chat_projection():
    assert _single_chat_event(row("text_delta", text="hello")) == {"role": "assistant", "text": "hello", "ts": 123.0, "message_id": "oar-12"}
    assert _single_chat_event(row("user_message", input="question", evidence="turn_item")) == {"role": "user", "text": "question", "ts": 123.0}
    for kind in ("compaction_start", "compaction_end", "compaction_started", "compaction_ended"):
        assert _single_chat_event(row(kind)) == {"role": "system", "kind": "compaction", "ts": 123.0, "message_id": "compaction:oar-12"}
    for kind in ("tool_call_started", "reasoning", "turn_active"):
        assert _single_chat_event(row(kind)) is None


def test_oar_activity_flip_and_reasoning():
    call = row("tool_call_started", callId="x", tool="bash", input={"command": "echo hi"})
    end = row("tool_call_ended", callId="x")
    assert scan_window_activity([call])[1] == {"label": "bash: echo hi", "running": True}
    assert scan_window_activity([call, end])[1] == {"label": "bash: echo hi", "running": False}
    assert scan_window_activity([end])[1] == {"label": None, "running": False}
    assert scan_window_activity([row("reasoning", content={"kind": "text", "text": "private"})])[1] == {"label": "thinking", "running": False}
