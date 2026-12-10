import json

from codoxear.rollout_chat_events import _single_chat_event
from codoxear.transcript_search import session_log_paths_for_search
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


def test_oar_history_discovers_only_logs_for_the_native_session(tmp_path):
    root = tmp_path / "sessions" / "oar"
    root.mkdir(parents=True)
    for name, session_id in (("first", "native-id"), ("other", "different-id"), ("resumed", "native-id")):
        (root / f"{name}.jsonl").write_text(json.dumps({"type": "oar_session_open", "sessionId": session_id}) + "\n")
    current = root / "resumed.jsonl"
    assert session_log_paths_for_search(current, agent_backend="oar", session_id="native-id") == [root / "first.jsonl", current]


def test_oar_activity_flip_and_reasoning():
    call = row("tool_call_started", callId="x", tool="bash", input={"command": "echo hi"})
    end = row("tool_call_ended", callId="x")
    assert scan_window_activity([call])[1] == {"label": "bash: echo hi", "running": True}
    assert scan_window_activity([call, end])[1] == {"label": "bash: echo hi", "running": False}
    assert scan_window_activity([end])[1] == {"label": None, "running": False}
    assert scan_window_activity([row("reasoning", content={"kind": "text", "text": "private"})])[1] == {"label": "thinking", "running": False}
