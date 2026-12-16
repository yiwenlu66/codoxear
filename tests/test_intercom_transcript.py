import json

from codoxear.message_routes import _read_last_user_request
from codoxear.rollout_chat_events import _single_chat_event
from codoxear.rollout_log import _read_chat_tail_page


def pi_user(text, **extra):
    return {"type": "message", "id": "delivery-1", "timestamp": "2026-01-01T12:00:00Z",
            "message": {"role": "user", "content": [{"type": "text", "text": text}]}, **extra}


def test_pi_intercom_envelopes_and_tagged_custom_message(tmp_path):
    messages = [
        pi_user("**📨 From researcher:**\n\nFound the cause.", tags=["intercom"]),
        pi_user("**📨 From worker (12345678)** (/repo)\n\nA second result."),
        {"type": "custom_message", "customType": "intercom_message", "id": "custom-1",
         "tags": ["intercom"], "content": "Subagent result\nSummary\nAll done."},
    ]
    events = [_single_chat_event(row) for row in messages]
    assert [(e["role"], e["kind"], e["intercom_source"], e["text"]) for e in events] == [
        ("system", "intercom", "researcher", "Found the cause."),
        ("system", "intercom", "worker (12345678)", "A second result."),
        ("system", "intercom", "Intercom", "Subagent result\nSummary\nAll done."),
    ]
    human = pi_user("Fix the issue")
    log = tmp_path / "session.jsonl"
    log.write_text("".join(json.dumps(x) + "\n" for x in [human, *messages]))
    tail, *_ = _read_chat_tail_page(log, limit=20)
    assert [e["role"] for e in tail] == ["user", "system", "system", "system"]
    found, _ = _read_last_user_request([log], skip_prefix="")
    assert found["text"] == "Fix the issue"


def test_oar_intercom_origin_and_compaction_remain_distinct():
    row = {"type": "oar_event", "seq": 8, "ts": 12.0,
           "origin": {"kind": "notification", "source": "intercom"},
           "body": {"kind": "turn_started", "input": "**📨 From worker (abcd)** (/repo)\n\nReady."}}
    event = _single_chat_event(row)
    assert (event["role"], event["kind"], event["intercom_source"], event["text"]) == ("system", "intercom", "worker (abcd)", "Ready.")
    row["body"]["input"] = '**📨 From worker** (/repo)\n\nTo reply, use the intercom tool: intercom(...)\n\nActual question'
    assert _single_chat_event(row)["text"] == "Actual question"
    compact = _single_chat_event({"type": "oar_event", "seq": 9, "body": {"kind": "compaction_end"}})
    assert compact["kind"] == "compaction" and "text" not in compact
