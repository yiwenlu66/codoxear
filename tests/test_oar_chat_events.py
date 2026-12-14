import json

from codoxear.agent_backend import get_agent_backend
from codoxear.message_routes import _line_may_hold_user_row, _read_last_user_request
from codoxear.rollout_chat_batch import _extract_chat_events
from codoxear.rollout_chat_events import _sidebar_conversation_ts, _single_chat_event
from codoxear.rollout_delivery import _extract_delivery_messages
from codoxear.rollout_idle import _analyze_log_chunk, _compute_idle_from_log
from codoxear.transcript_search import session_log_paths_for_search
from codoxear.activity_peek import format_tool_label, scan_window_activity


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


INTERCOM_ORIGIN = {"kind": "notification", "source": "intercom"}


def test_oar_internal_origin_marks_only_user_rows_as_agent_internal_delivery():
    intercom = {**row("turn_started", requestId="ic-1", input="**From worker-b**: ping"), "origin": INTERCOM_ORIGIN}
    assert _single_chat_event(intercom) == {
        "role": "user",
        "text": "**From worker-b**: ping",
        "ts": 123.0,
        "message_id": "oar-user-ic-1",
        "agent_internal_delivery": True,
    }
    automation = {**row("user_message", input="nightly check"), "origin": {"kind": "automation"}}
    assert _single_chat_event(automation)["agent_internal_delivery"] is True
    # A human turn, explicitly or by omission, is the user's own request.
    for origin in ({"kind": "user"}, None, "notification", {"source": "intercom"}):
        typed = row("turn_started", requestId="h-1", input="typed")
        if origin is not None:
            typed["origin"] = origin
        assert "agent_internal_delivery" not in _single_chat_event(typed)
    # The flag is a property of user input only; the reply stays a normal reply.
    reply = {**row("text_delta", text="pong"), "origin": INTERCOM_ORIGIN}
    assert _single_chat_event(reply) == {"role": "assistant", "text": "pong", "ts": 123.0, "message_id": "oar-12"}


def test_oar_intercom_turn_is_busy_rendered_and_skipped_by_restate(tmp_path):
    human = {**row("turn_started", requestId="h-1", input="Fix the flaky test"), "seq": 1, "ts": 10.0}
    human_reply = {**row("text_delta", text="Fixed."), "seq": 2, "ts": 11.0}
    human_end = {**row("turn_ended", outcome={"kind": "completed"}), "seq": 3, "ts": 12.0}
    intercom = {**row("turn_started", requestId="ic-1", input="**From worker-b**: rerun it"), "seq": 4, "ts": 20.0,
                "origin": INTERCOM_ORIGIN}
    working = {**row("tool_call_started", callId="c1", tool="run_command"), "seq": 5, "ts": 21.0}
    intercom_end = {**row("turn_ended", outcome={"kind": "completed"}), "seq": 6, "ts": 22.0}

    # The agent genuinely works an intercom turn: it opens busy and closes on turn_ended.
    open_chunk = [intercom, working]
    assert _analyze_log_chunk(open_chunk)[-1].turn_open is True
    assert _analyze_log_chunk([intercom, working, intercom_end])[-1].turn_open is False
    log = tmp_path / "oar.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in [human, human_reply, human_end, intercom, working]), encoding="utf-8")
    assert _compute_idle_from_log(log) is False

    # Restate quotes the human request, not the delivery that came after it.
    found, _stats = _read_last_user_request([log], skip_prefix="")
    assert found is not None and found["text"] == "Fix the flaky test"
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(intercom_end) + "\n")
    assert _compute_idle_from_log(log) is True

    # The delivery still renders for the reader.
    events, _counts, flags, _diag = _extract_chat_events([human, human_reply, human_end, intercom, working, intercom_end])
    assert [(e["role"], e["text"], e.get("agent_internal_delivery", False)) for e in events] == [
        ("user", "Fix the flaky test", False),
        ("assistant", "Fixed.", False),
        ("user", "**From worker-b**: rerun it", True),
    ]
    assert flags["turn_start"] is True and flags["turn_end"] is True


def test_oar_session_name_rows_are_not_chat_and_do_not_move_turn_state(tmp_path):
    name_row = {"type": "oar_session_name", "ts": 30.0, "name": "worker-a"}
    assert _single_chat_event(name_row) is None
    started = {**row("turn_started", input="go"), "ts": 10.0}
    assert _analyze_log_chunk([started, name_row])[-1].turn_open is True
    ended = {**row("turn_ended", outcome={"kind": "completed"}), "ts": 11.0}
    log = tmp_path / "oar.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in [started, ended, name_row]), encoding="utf-8")
    assert _compute_idle_from_log(log) is True
    assert _sidebar_conversation_ts(name_row) is None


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
    assert _single_chat_event(row("turn_ended", outcome={"kind": "aborted"})) == {
        "role": "assistant", "message_class": "info", "text": "Interrupted.",
        "message_id": "oar-aborted-12", "ts": 123.0,
    }
    without_ts = row("turn_ended", outcome={"kind": "aborted"})
    without_ts.pop("ts")
    assert "ts" not in _single_chat_event(without_ts)
    without_ts["agentPath"] = ["child"]
    assert _single_chat_event(without_ts) is None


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
    assert format_tool_label("run_command", '{"Cwd":"/tmp","CommandLine":"echo hi"}') == "bash: echo hi"
    assert format_tool_label("run_command", '{"CommandLine":"echo hi"}') == "bash: echo hi"


def test_oar_sidebar_conversation_ts():
    assert _sidebar_conversation_ts(row("turn_started", input="hi")) == 123.0
    assert _sidebar_conversation_ts(row("user_message", input="hi")) == 123.0
    assert _sidebar_conversation_ts(row("text_delta", text="reply")) == 123.0
    assert _sidebar_conversation_ts(row("turn_started", input="")) is None
    assert _sidebar_conversation_ts(row("text_delta", text="")) is None
    assert _sidebar_conversation_ts(row("tool_call_started", tool="run_command")) is None
    subagent = {"type": "oar_event", "seq": 15, "ts": 200.0, "agentPath": ["child"], "body": {"kind": "text_delta", "text": "sub"}}
    assert _sidebar_conversation_ts(subagent) is None


def test_oar_extract_chat_events_lifecycle_and_counters():
    batch = [
        row("turn_started", requestId="r1", input="run check"),
        row("reasoning", content={"kind": "text", "text": "thinking"}),
        row("tool_call_started", callId="c1", tool="run_command", input={"CommandLine": "ls"}),
        {"type": "oar_event", "seq": 13, "ts": 124.0, "agentPath": ["child"], "body": {"kind": "tool_call_started", "callId": "c2", "tool": "sub_tool"}},
        row("text_delta", text="all good"),
        row("turn_ended", outcome={"kind": "completed"}),
    ]
    events, counts, flags, diag = _extract_chat_events(batch)
    assert [e["role"] for e in events] == ["user", "assistant"]
    assert counts["thinking"] == 1
    assert counts["tool"] == 1
    assert flags == {"turn_start": True, "turn_end": True, "turn_aborted": False}
    assert diag == {"tool_names": ["run_command"], "last_tool": "run_command"}

    interrupted, _counts, aborted_flags, _diag = _extract_chat_events([row("turn_ended", outcome={"kind": "aborted"})])
    assert [(e["message_class"], e["text"]) for e in interrupted] == [("info", "Interrupted.")]
    assert aborted_flags == {"turn_start": False, "turn_end": False, "turn_aborted": True}


def test_oar_analyze_log_chunk_turn_state_and_counters():
    chunk_open = [
        {**row("turn_started", input="go"), "ts": 10.0},
        {**row("reasoning", content={"kind": "text", "text": "hmm"}), "ts": 11.0},
        {**row("tool_call_started", callId="c1", tool="run_command"), "ts": 12.0},
        {**row("tool_call_ended", callId="c1"), "ts": 13.0},
    ]
    d_th, d_th_tok, d_tools, d_sys, last_ts, _tok, _events, state = _analyze_log_chunk(chunk_open)
    assert (d_th, d_th_tok, d_tools, d_sys) == (1, 0, 1, 0)
    assert last_ts == 10.0
    assert state.turn_open is True
    assert state.counters_reset is True

    chunk_close = [
        {**row("text_delta", text="done"), "ts": 15.0},
        {**row("turn_ended", outcome={"kind": "completed"}), "ts": 16.0},
    ]
    _d_th, _d_th_tok, _d_tools, _d_sys, last_ts2, _tok2, _events2, state2 = _analyze_log_chunk(chunk_close, initial_turn_open=True)
    assert last_ts2 == 15.0
    assert state2.turn_open is False


def test_oar_delivery_messages_classify_commentary_and_final():
    objs = [
        {**row("turn_started", input="check"), "seq": 1, "ts": 100.0},
        {**row("text_delta", text="Checking now."), "seq": 2, "ts": 101.0},
        {**row("tool_call_started", callId="c1", tool="run_command"), "seq": 3, "ts": 102.0},
        {**row("tool_call_ended", callId="c1"), "seq": 4, "ts": 103.0},
        {"type": "oar_event", "seq": 5, "ts": 104.0, "agentPath": ["child"], "body": {"kind": "text_delta", "text": "subagent noise"}},
        {**row("text_delta", text="Final result."), "seq": 6, "ts": 105.0},
        {"type": "oar_event", "seq": 7, "ts": 105.5, "agentPath": ["child"], "body": {"kind": "tool_call_started", "callId": "sub1", "tool": "sub"}},
        {**row("turn_ended", outcome={"kind": "completed"}), "seq": 8, "ts": 106.0},
    ]
    delivered = _extract_delivery_messages(objs)
    assert [(m.message_class, m.text, m.ts) for m in delivered] == [
        ("commentary", "Checking now.", 101.0),
        ("final_response", "Final result.", 105.0),
    ]
