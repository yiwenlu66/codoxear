import json
import threading
from unittest.mock import Mock

import pytest

from codoxear import voice_push
from codoxear.voice_push import ClassifiedAssistantMessage, VoicePushCoordinator


@pytest.fixture
def coordinator(tmp_path, monkeypatch):
    monkeypatch.setattr(voice_push, "_default_vapid_subject", lambda: "mailto:test@example.com")
    monkeypatch.setattr(VoicePushCoordinator, "_ensure_vapid_keys", lambda self: None)
    hls = Mock()
    hls.snapshot.return_value = {}
    hls.append_audio.return_value = 1
    monkeypatch.setattr(voice_push, "MergedHLSStream", lambda **kwargs: hls)
    stop = threading.Event()
    stop.set()  # Tests drive the real worker methods, never racing a background worker.
    closed = [True]
    coord = VoicePushCoordinator(
        app_dir=tmp_path, stop_event=stop, settings_path=tmp_path / "settings.json",
        subscriptions_path=tmp_path / "subscriptions.json", delivery_ledger_path=tmp_path / "ledger.json",
        vapid_private_key_path=tmp_path / "vapid.pem", rest_closed=lambda: closed[0],
    )
    client = Mock()
    client.summarize.return_value = "work finished"
    client.synthesize.return_value = b"audio"
    coord._client = client
    push = Mock()
    monkeypatch.setattr(voice_push, "send_web_push_notifications", push)
    coord.set_settings({"tts_api_key": "fake", "tts_enabled_for_final_response": True, "tts_enabled_for_commentary": True})
    coord.listener_heartbeat(client_id="phone", enabled=True)
    return coord, closed, client, push, hls, tmp_path


def test_closed_messages_never_call_summary_push_or_narration(coordinator):
    coord, closed, client, push, hls, path = coordinator
    coord.observe_messages(session_id="s1", session_display_name="Work", messages=[
        ClassifiedAssistantMessage("final", "final_response", "The work is finished.", 1),
        ClassifiedAssistantMessage("commentary", "commentary", "Working on the remaining files.", 2),
    ])
    client.summarize.assert_not_called()
    client.synthesize.assert_not_called()
    push.assert_not_called()
    hls.append_audio.assert_not_called()
    assert coord._queue == []
    ledger = json.loads((path / "ledger.json").read_text())
    for row in ledger.values():
        assert row["summary_status"] == row["push_status"] == row["narrated_status"] == "skipped"
        assert row["skip_reason"] == "rest"
        assert row["notification_text"] == row["summary_text"] == ""
    coord._load_delivery_ledger()
    assert coord._delivery_ledger["final"]["skip_reason"] == "rest"
    closed[0] = False
    # Suppressed responses are not replayed after the window.
    coord.observe_messages(session_id="s1", session_display_name="Work", messages=[
        ClassifiedAssistantMessage("final", "final_response", "The work is finished.", 1),
    ])
    client.summarize.assert_not_called()


def test_summary_started_before_boundary_cannot_push_after_boundary(coordinator):
    coord, closed, client, push, _hls, _path = coordinator
    closed[0] = False
    def complete_during_rest(**kwargs):
        closed[0] = True
        return "a private result"
    client.summarize.side_effect = complete_during_rest
    coord.observe_messages(session_id="s1", session_display_name="Work", messages=[
        ClassifiedAssistantMessage("crossing", "final_response", "The work is finished.", 1),
    ])
    client.summarize.assert_called_once()
    client.synthesize.assert_not_called()
    push.assert_not_called()
    assert coord._delivery_ledger["crossing"]["skip_reason"] == "rest"


def test_queued_prepared_and_playing_audio_stop_during_rest(coordinator):
    coord, closed, client, push, hls, _path = coordinator
    closed[0] = False
    coord.observe_messages(session_id="s1", session_display_name="Work", messages=[
        ClassifiedAssistantMessage("queued", "final_response", "The work is finished.", 1),
    ])
    task = coord._queue[0]
    coord._process_task(task)
    client.synthesize.assert_called_once()
    prepared = coord._prepared
    assert prepared is not None
    client.reset_mock()
    closed[0] = True
    coord._process_task(task)
    coord._append_prepared(prepared)
    coord._playing_task = task
    coord._keepalive_sweep()
    client.summarize.assert_not_called()
    client.synthesize.assert_not_called()
    hls.append_audio.assert_not_called()
    hls.reset.assert_called_once()
    assert not coord._queue and coord._prepared is None and coord._playing_task is None
    assert coord._delivery_ledger["queued"]["narrated_status"] == "skipped"
    assert coord._delivery_ledger["queued"]["skip_reason"] == "rest"
