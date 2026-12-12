from pathlib import Path

import pytest

from codoxear.sessiond_state import State
from codoxear.sessiond_state import _busy_value_after_log_batch as _busy_value_after_log_batch_impl
from codoxear.sessiond_state import _log_busy_signals as _log_busy_signals_impl
from codoxear.sessiond_state import _read_jsonl_from_offset
from pi_rows import as_pi, as_pi_rows


def _log_busy_signals(obj):
    return _log_busy_signals_impl(as_pi(obj))


def _busy_value_after_log_batch(objs):
    return _busy_value_after_log_batch_impl(as_pi_rows(objs))


def test_sessiond_state_dataclass_and_missing_log_reader_contract(tmp_path: Path) -> None:
    state = State(
        session_id=None,
        codex_pid=123,
        log_path=tmp_path / "missing.jsonl",
        sock_path=tmp_path / "session.sock",
        pty_master_fd=4,
        start_ts=1.5,
    )

    assert state.busy is False
    assert state.output_tail == ""
    assert state.log_off == 0
    assert _read_jsonl_from_offset(state.log_path, 99) == ([], 99)


def test_sessiond_busy_reducer_handles_pi_rows_in_order() -> None:
    codex_user = {"type": "event_msg", "payload": {"type": "user_message", "message": "run"}}
    codex_done = {"type": "message", "message": {"role": "assistant", "content": [{"type": "text", "text": "done"}], "stopReason": "stop"}}
    pi_user = {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "run"}]}}
    pi_done = {"type": "message", "message": {"role": "assistant", "content": [{"type": "text", "text": "done"}], "stopReason": "end_turn"}}
    cc_user = {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": "run"}]}}
    cc_done = {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"}}

    assert _log_busy_signals(codex_user) == (True, False)
    assert _log_busy_signals(codex_done) == (False, True)
    assert _log_busy_signals(pi_user) == (True, False)
    assert _log_busy_signals(pi_done) == (False, True)
    assert _log_busy_signals(cc_user) == (True, False)
    assert _log_busy_signals(cc_done) == (False, True)
    assert _busy_value_after_log_batch([codex_user, codex_done, pi_user, pi_done, cc_user, cc_done]) is False
    assert _busy_value_after_log_batch([codex_done, cc_user]) is True


def test_sessiond_sweep_settles_send_latch_with_settings_only_growth(tmp_path: Path) -> None:
    # Regression: the sessiond sweep shares _should_clear_busy_state but its
    # State lacked the send-latch fields, so a confirmed send that opened no
    # turn crashed the watcher with AttributeError. A Pi /model-style send
    # (only non-turn log growth) must now settle after the quiet window.
    from codoxear.broker import BUSY_QUIET_SECONDS
    from codoxear.broker import FIRST_SEND_QUIET_SECONDS
    from codoxear.broker import _mark_busy_state_idle
    from codoxear.broker import _should_clear_busy_state

    state = State(
        session_id=None,
        codex_pid=123,
        log_path=tmp_path / "missing.jsonl",
        sock_path=tmp_path / "session.sock",
        pty_master_fd=4,
        start_ts=1.5,
        busy=True,
        turn_open=True,
        last_turn_activity_ts=10.0,
        send_latch_log_off=42,
        send_latch_activity_ts=10.0,
        send_latch_id="sessiond-send",
    )
    state.log_off = 43

    # No backend turn activity has been observed in this process, so the
    # extended first-send window applies: the latch outlives the normal quiet
    # window and settles only after the first-send window.
    assert _should_clear_busy_state(state, 10.0 + BUSY_QUIET_SECONDS + 0.01) is False
    assert _should_clear_busy_state(state, 10.0 + FIRST_SEND_QUIET_SECONDS - 0.01) is False
    assert _should_clear_busy_state(state, 10.0 + FIRST_SEND_QUIET_SECONDS + 0.01) is True
    settled_at = 10.0 + FIRST_SEND_QUIET_SECONDS + 0.01
    _mark_busy_state_idle(state, settled_at)
    assert state.busy is False
    assert state.last_interrupted_idle_ts > 0.0
    assert state.send_latch_id is None
    # sessiond has no backend-side probe, so silence only ever yields the
    # honest "unconfirmed" claim; a give-back needs positive proof.
    assert state.send_verdict == {
        "send_id": "sessiond-send",
        "verdict": "unconfirmed",
        "reason": "silence",
        "ts": settled_at,
    }
