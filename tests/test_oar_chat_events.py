import json

from codoxear.agent_backend import get_agent_backend
from codoxear.message_routes import _line_may_hold_user_row, _read_last_user_request
from codoxear.rollout_chat_events import _single_chat_event
from codoxear.transcript_search import session_log_paths_for_search
from codoxear.activity_peek import scan_window_activity


def row(kind, **body):
    return {"type": "oar_event", "seq": 12, "ts": 123.0, "agentPath": [], "body": {"kind": kind, **body}}


def test_oar_chat_projection():
    assert _single_chat_event(row("text_delta", text="hello")) == {"role": "assistant", "text": "hello", "ts": 123.0, "message_id": "oar-12"}
    assert _single_chat_event(row("user_message", input="question", evidence="turn_item")) == {"role": "user", "text": "question", "ts": 123.0}
    assert _single_chat_event(row("turn_started", requestId="req-7", input="prompt text")) == {
        "role": "user",
        "text": "prompt text",
        "ts": 123.0,
        "message_id": "oar-user-req-7",
    }
    assert _single_chat_event(row("turn_started", input="fallback seq")) == {
        "role": "user",
        "text": "fallback seq",
        "ts": 123.0,
        "message_id": "oar-user-12",
    }
    no_seq_row = {"type": "oar_event", "ts": 123.0, "agentPath": [], "body": {"kind": "turn_started", "input": "no id"}}
    assert _single_chat_event(no_seq_row) == {"role": "user", "text": "no id", "ts": 123.0}
    for kind in ("compaction_start", "compaction_end", "compaction_started", "compaction_ended"):
        assert _single_chat_event(row(kind)) == {"role": "system", "kind": "compaction", "ts": 123.0, "message_id": "compaction:oar-12"}
    for kind in ("tool_call_started", "reasoning", "turn_active"):
        assert _single_chat_event(row(kind)) is None


def test_oar_ignores_subagent_events():
    subagent_text = {"type": "oar_event", "seq": 20, "ts": 124.0, "agentPath": ["child"], "body": {"kind": "text_delta", "text": "hidden"}}
    subagent_turn = {"type": "oar_event", "seq": 21, "ts": 124.0, "agentPath": ["child"], "body": {"kind": "turn_started", "input": "subprompt"}}
    assert _single_chat_event(subagent_text) is None
    assert _single_chat_event(subagent_turn) is None


def test_oar_error_and_failed_turn_ended_projection():
    err_row = {"type": "oar_error", "ts": 456.5, "code": "bridge_crash", "message": "bridge crashed"}
    assert _single_chat_event(err_row) == {
        "role": "assistant",
        "message_class": "error",
        "text": "bridge crashed",
        "ts": 456.5,
        "message_id": "oar-error-456.5",
    }
    assert _single_chat_event({"type": "oar_error", "ts": 456.5, "message": ""}) is None

    failed_turn = row("turn_ended", outcome={"kind": "failed", "message": "rate limited"})
    assert _single_chat_event(failed_turn) == {
        "role": "assistant",
        "message_class": "error",
        "text": "rate limited",
        "ts": 123.0,
        "message_id": "oar-turn-err-12",
    }
    failed_reason = row("turn_ended", outcome={"kind": "failed", "reason": "quota exceeded"})
    assert _single_chat_event(failed_reason)["text"] == "quota exceeded"
    failed_failure = row("turn_ended", outcome={"kind": "failed", "failure": "auth"})
    assert _single_chat_event(failed_failure)["text"] == "auth"
    assert _single_chat_event(row("turn_ended", outcome={"kind": "completed"})) is None
    assert _single_chat_event(row("turn_ended", outcome={"kind": "aborted"})) is None


def test_oar_run_settings_from_log_and_rows(tmp_path):
    backend = get_agent_backend("oar")
    rows_list = [
        {"type": "oar_settings", "ts": 1.0, "model": "gemini-3-pro", "effort": None},
        {"type": "oar_event", "ts": 2.0, "agentPath": ["child"], "body": {"kind": "model", "model": "sub-model"}},
        {"type": "oar_event", "ts": 3.0, "agentPath": [], "body": {"kind": "effort", "effort": "medium"}},
        {"type": "oar_settings", "ts": 4.0, "model": "gemini-3-ultra", "effort": "high"},
    ]
    assert backend.run_settings_from_log_rows(rows_list) == (None, "gemini-3-ultra", "high")
    log = tmp_path / "session.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in rows_list) + "\n", encoding="utf-8")
    assert backend.read_run_settings_from_log(log) == (None, "gemini-3-ultra", "high")
    assert backend.read_run_settings_from_log(tmp_path / "missing.jsonl") == (None, None, None)


def test_oar_last_user_prefilter_and_lookup(tmp_path):
    line = json.dumps(row("turn_started", requestId="r1", input="Find the bug")).encode("utf-8")
    assert _line_may_hold_user_row(line)
    log = tmp_path / "oar.jsonl"
    log.write_bytes(
        line + b"\n"
        + json.dumps(row("text_delta", text="Working on it")).encode("utf-8") + b"\n"
    )
    found, _stats = _read_last_user_request([log], skip_prefix="")
    assert found is not None
    assert found["text"] == "Find the bug"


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
