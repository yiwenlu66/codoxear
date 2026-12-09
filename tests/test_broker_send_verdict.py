from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

import pytest

from codoxear.broker import BUSY_QUIET_SECONDS
from codoxear.broker_control import _handle_broker_control_connection
from codoxear.broker_log_binding import BrokerLogBinding
from codoxear.broker_log_binding import BrokerLogSeed
from codoxear.broker_log_binding import _apply_broker_log_binding_to_state
from codoxear.broker_log_watcher import _apply_log_objects_to_state
from codoxear.broker_turn_state import State
from codoxear.broker_turn_state import _close_turn_state
from codoxear.broker_turn_state import _mark_busy_state_idle
from codoxear.broker_turn_state import _should_clear_busy_state
from codoxear.broker_turn_state import _update_busy_from_pty_text
from codoxear.broker_turn_state import mark_backend_ready
from codoxear.broker_turn_state import apply_pi_prompt_receipt
from codoxear.broker_turn_state import _mark_explicit_interrupt_request
from codoxear.broker_turn_state import undelivered_evidence
from codoxear.pi_bridge_control import PiInputState


def _state() -> State:
    return State(
        codex_pid=1,
        pty_master_fd=9,
        cwd="/tmp",
        start_ts=0.0,
        codex_home=Path("/tmp"),
        sessions_dir=Path("/tmp"),
    )


def _run_handler(
    state: State | None,
    command: str,
    request: dict[str, Any] | None = None,
    *,
    inject: Callable[..., None] | None = None,
    now: Callable[[], float] = lambda: 10.0,
    probe_input_state: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def handle_connection(_conn: Any, *, handlers: dict[str, Callable[..., Any]], **_kwargs: Any) -> None:
        response, after_reply = handlers[command](request or {})
        captured["response"] = response
        captured["after_reply"] = after_reply
        if after_reply is not None:
            after_reply()

    with patch("codoxear.broker_control._handle_control_socket_connection", handle_connection):
        _handle_broker_control_connection(
            object(),
            lock=threading.Lock(),
            get_state=lambda: state,
            seq_bytes=lambda value: value.encode("utf-8"),
            encode_enter=lambda: b"\r",
            write_all=lambda _fd, _data: None,
            inject=inject or (lambda _fd, **_kwargs: None),
            now=now,
            teardown_managed_process_group=lambda: None,
            update_codex_settings=None,
            probe_input_state=probe_input_state,
        )
    return captured


def _settle_latch(state: State, *, now_ts: float, editor_text: str | None = None) -> None:
    assert _should_clear_busy_state(
        state,
        now_ts,
        busy_quiet_seconds=BUSY_QUIET_SECONDS,
        busy_interrupt_grace_seconds=BUSY_QUIET_SECONDS,
    )
    _mark_busy_state_idle(state, now_ts, editor_text=editor_text)


def _probe(*, ui_prompt_open: bool = False, editor_text: str | None = None) -> Any:
    return PiInputState(ui_prompt_open=ui_prompt_open, editor_text=editor_text)


def _unconfirmed(send_id: str, ts: float) -> dict[str, Any]:
    return {"send_id": send_id, "verdict": "unconfirmed", "reason": "silence", "ts": ts}


def test_silent_latch_publishes_unconfirmed_never_undelivered() -> None:
    """Silence is what a slow preflight looks like, so it may not retract a prompt."""
    state = _state()

    result = _run_handler(state, "send", {"text": "recover this prompt", "send_id": "send-1"})

    assert result["response"] == {"queued": False, "queue_len": 0}
    assert state.send_latch_id == "send-1"
    _settle_latch(state, now_ts=10.5 + BUSY_QUIET_SECONDS)

    assert state.send_latch_id is None
    assert state.send_verdict == {
        "send_id": "send-1",
        "verdict": "unconfirmed",
        "reason": "silence",
        "ts": 10.5 + BUSY_QUIET_SECONDS,
    }
    assert isinstance(state.send_verdict["ts"], float)


def test_ui_prompt_at_injection_is_proof_so_the_verdict_is_undelivered() -> None:
    """A blocking dialog owned the keyboard: those keys never reached the loop."""
    state = _state()

    _run_handler(
        state,
        "send",
        {"text": "eaten by a dialog", "send_id": "send-dialog"},
        probe_input_state=lambda: _probe(ui_prompt_open=True, editor_text=""),
    )

    assert state.send_latch_id == "send-dialog"
    assert state.send_latch_ui_prompt_at_send is True
    _settle_latch(state, now_ts=10.5 + BUSY_QUIET_SECONDS)

    assert state.send_verdict == {
        "send_id": "send-dialog",
        "verdict": "undelivered",
        "reason": "ui_prompt",
        "ts": 10.5 + BUSY_QUIET_SECONDS,
    }


def test_editor_still_holding_the_prompt_is_proof_so_the_verdict_is_undelivered() -> None:
    state = _state()
    _run_handler(state, "send", {"text": "  never submitted\n text ", "send_id": "send-editor"})

    assert undelivered_evidence(state, editor_text="never submitted text") == "editor_holds_text"
    _settle_latch(state, now_ts=10.5 + BUSY_QUIET_SECONDS, editor_text="never submitted text")

    assert state.send_verdict == {
        "send_id": "send-editor",
        "verdict": "undelivered",
        "reason": "editor_holds_text",
        "ts": 10.5 + BUSY_QUIET_SECONDS,
    }


def test_empty_editor_is_consumption_not_proof_so_the_verdict_stays_unconfirmed() -> None:
    state = _state()
    _run_handler(state, "send", {"text": "slow but accepted", "send_id": "send-slow"})

    assert undelivered_evidence(state, editor_text="") is None
    _settle_latch(state, now_ts=10.5 + BUSY_QUIET_SECONDS, editor_text="")

    assert state.send_verdict["verdict"] == "unconfirmed"


def test_editor_holding_different_text_is_not_proof() -> None:
    """A non-empty editor that is not exactly our prompt is a new message, not a swallow."""
    state = _state()
    _run_handler(state, "send", {"text": "ok", "send_id": "send-other"})

    assert undelivered_evidence(state, editor_text="ok, and then the next thing") is None
    assert undelivered_evidence(state, editor_text="something else entirely") is None
    # Exactly the submitted prompt, whatever its line layout, is the proof.
    assert undelivered_evidence(state, editor_text="  ok\n") == "editor_holds_text"


def test_silence_reason_names_what_the_probe_learned() -> None:
    from codoxear.broker_turn_state import silence_reason

    assert silence_reason(None) == "silence"
    assert silence_reason("") == "silence:editor-empty"
    assert silence_reason("   \n") == "silence:editor-empty"
    assert silence_reason("somebody else's draft") == "silence:editor-other"
    assert max(len(silence_reason(value)) for value in (None, "", "x")) <= 64


def test_unavailable_probe_is_never_proof() -> None:
    state = _state()
    _run_handler(state, "send", {"text": "no bridge", "send_id": "send-nobridge"})

    assert undelivered_evidence(state, editor_text=None) is None


def test_probe_failure_does_not_claim_a_dialog() -> None:
    state = _state()

    def boom() -> Any:
        raise RuntimeError("bridge unavailable")

    _run_handler(state, "send", {"text": "probe raised", "send_id": "send-boom"}, probe_input_state=boom)

    assert state.send_latch_ui_prompt_at_send is False
    _settle_latch(state, now_ts=10.5 + BUSY_QUIET_SECONDS)
    assert state.send_verdict["verdict"] == "unconfirmed"


def test_reduced_user_row_prevents_undelivered_verdict() -> None:
    state = _state()
    _run_handler(state, "send", {"text": "backend received this", "send_id": "send-2"})

    _apply_log_objects_to_state(
        state,
        [{"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "backend received this"}]}}],
        now=lambda: 10.1,
    )

    assert not _should_clear_busy_state(
        state,
        10.1 + BUSY_QUIET_SECONDS + 1.0,
        busy_quiet_seconds=BUSY_QUIET_SECONDS,
        busy_interrupt_grace_seconds=BUSY_QUIET_SECONDS,
    )
    _close_turn_state(state)
    assert state.send_latch_id is None
    assert state.send_verdict is None


def test_slash_command_never_publishes_undelivered_verdict() -> None:
    state = _state()
    _run_handler(state, "send", {"text": "/model x", "send_id": "command-1"})

    assert state.send_latch_id is None
    _settle_latch(state, now_ts=10.5 + BUSY_QUIET_SECONDS)

    assert state.send_verdict is None


def test_busy_origin_send_never_publishes_undelivered_verdict() -> None:
    state = _state()
    state.busy = True
    state.turn_open = True
    state.last_turn_activity_ts = 5.0

    _run_handler(state, "send", {"text": "steer the running turn", "send_id": "steer-1"})

    assert state.send_latch_id is None
    _settle_latch(state, now_ts=10.5 + BUSY_QUIET_SECONDS)

    assert state.send_verdict is None


def test_verdict_survives_later_delivered_send_and_a_new_verdict_replaces_it() -> None:
    state = _state()
    _run_handler(state, "send", {"text": "first swallowed", "send_id": "send-a"})
    _settle_latch(state, now_ts=10.5 + BUSY_QUIET_SECONDS)
    first_verdict = dict(state.send_verdict or {})

    _run_handler(state, "send", {"text": "second delivered", "send_id": "send-b"}, now=lambda: 20.0)
    _apply_log_objects_to_state(
        state,
        [{"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "second delivered"}]}}],
        now=lambda: 20.1,
    )
    _close_turn_state(state)

    assert state.send_verdict == first_verdict

    _run_handler(state, "send", {"text": "third swallowed", "send_id": "send-c"}, now=lambda: 30.0)
    _settle_latch(state, now_ts=30.5 + BUSY_QUIET_SECONDS)

    assert state.send_verdict == {
        "send_id": "send-c",
        "verdict": "unconfirmed",
        "reason": "silence",
        "ts": 30.5 + BUSY_QUIET_SECONDS,
    }


@pytest.mark.parametrize("send_id", [None, 3, "contains space", "bad/slash", "x" * 121])
def test_invalid_send_ids_are_ignored(send_id: object) -> None:
    state = _state()
    _run_handler(state, "send", {"text": "swallowed", "send_id": send_id})

    assert state.send_latch_id is None
    _settle_latch(state, now_ts=10.5 + BUSY_QUIET_SECONDS)

    assert state.send_verdict is None


def test_state_response_copies_send_verdict() -> None:
    state = _state()
    state.send_verdict = {"send_id": "send-copy", "verdict": "unconfirmed", "reason": "silence", "ts": 7.0}

    response = _run_handler(state, "state", {"verdict_schema": 2})["response"]
    assert response["send_verdict"] == state.send_verdict

    response["send_verdict"]["send_id"] = "mutated"
    assert state.send_verdict == {"send_id": "send-copy", "verdict": "unconfirmed", "reason": "silence", "ts": 7.0}


def test_an_older_server_is_never_told_about_an_unverified_judgement() -> None:
    """Schema-1 peers retract the prompt on any `undelivered`, so silence is withheld."""
    state = _state()
    state.send_verdict = {"send_id": "send-copy", "verdict": "unconfirmed", "reason": "silence", "ts": 7.0}

    assert _run_handler(state, "state")["response"]["send_verdict"] is None
    assert _run_handler(state, "state", {"verdict_schema": 1})["response"]["send_verdict"] is None

    state.send_verdict = {"send_id": "send-copy", "verdict": "undelivered", "reason": "ui_prompt", "ts": 7.0}
    assert _run_handler(state, "state")["response"]["send_verdict"] == state.send_verdict


def test_inject_failure_restores_previous_latch_and_verdict() -> None:
    state = _state()
    state.send_latch_id = "previous-latch"
    state.send_latch_text_sha256 = "previous-digest"
    state.send_latch_accepted = True
    state.send_verdict = {"send_id": "previous-send", "verdict": "undelivered", "ts": 4.0}

    result = _run_handler(
        state,
        "send",
        {"text": "will not inject", "send_id": "new-send", "sync": True},
        inject=lambda _fd, **_kwargs: (_ for _ in ()).throw(OSError("write failed")),
    )

    assert result["response"] == {"error": "write failed", "commit_unknown": True}
    assert state.send_latch_id == "previous-latch"
    assert state.send_latch_text_sha256 == "previous-digest"
    assert state.send_latch_accepted is True
    assert state.send_verdict == {"send_id": "previous-send", "verdict": "undelivered", "ts": 4.0}


# --- first-turn judgement: what counts as evidence the backend did not act ---

QUIET = BUSY_QUIET_SECONDS


def _can_settle(state: State, now_ts: float) -> bool:
    return _should_clear_busy_state(
        state,
        now_ts,
        busy_quiet_seconds=BUSY_QUIET_SECONDS,
        busy_interrupt_grace_seconds=BUSY_QUIET_SECONDS,
    )


def test_pi_working_indicator_prevents_undelivered_verdict_for_first_prompt() -> None:
    """A fresh Pi session persists nothing until its first assistant row.

    Pi buffers the whole session (header + user message) in memory and creates
    the session file only when the first assistant message arrives, so the
    broker has no bound log and no row to observe while the request is in
    flight. The TUI's working indicator is then the only proof that Pi read and
    accepted the submitted prompt, and a working backend is not an undelivered
    prompt.
    """
    state = _state()
    _run_handler(state, "send", {"text": "first prompt of a fresh session", "send_id": "fresh-1"})
    assert state.log_path is None

    _update_busy_from_pty_text(state, "\x1b]9;4;3\x07", 10.2)

    assert not _can_settle(state, 10.2 + 10 * QUIET)

    _apply_log_objects_to_state(
        state,
        [{"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "first prompt of a fresh session"}]}}],
        now=lambda: 16.0,
    )
    _close_turn_state(state)

    assert state.send_verdict is None


def test_working_indicator_message_alone_also_counts_as_backend_activity() -> None:
    state = _state()
    _run_handler(state, "send", {"text": "prompt", "send_id": "fresh-2"})

    _update_busy_from_pty_text(state, "Working...", 10.4)

    assert state.last_turn_activity_ts == 10.4
    assert not _can_settle(state, 10.4 + 10 * QUIET)


def test_send_injected_before_readiness_waits_for_the_readiness_marker() -> None:
    """A send typed while Pi is still booting has not been offered to it yet."""
    state = _state()
    _run_handler(state, "send", {"text": "typed during boot", "send_id": "boot-1"})

    mark_backend_ready(state, 12.0)

    assert not _can_settle(state, 12.0 + QUIET - 0.25)
    # Pi's UI consumed the buffered prompt as it came up.
    _update_busy_from_pty_text(state, "Working...", 12.05)
    assert not _can_settle(state, 12.05 + 10 * QUIET)


def test_readiness_marker_does_not_postpone_judging_a_silent_latch() -> None:
    """Silence after readiness is judged from readiness on, not from the send."""

    state = _state()
    _run_handler(state, "send", {"text": "eaten by the startup gate", "send_id": "gate-1"})

    mark_backend_ready(state, 11.0)

    assert not _can_settle(state, 11.0 + QUIET - 0.25)
    _settle_latch(state, now_ts=11.0 + QUIET)

    assert state.send_verdict == _unconfirmed("gate-1", 11.0 + QUIET)


def test_readiness_before_the_send_does_not_delay_judging() -> None:
    state = _state()
    mark_backend_ready(state, 5.0)

    _run_handler(state, "send", {"text": "swallowed", "send_id": "ready-1"})
    _settle_latch(state, now_ts=10.5 + QUIET)

    assert state.send_verdict == _unconfirmed("ready-1", 10.5 + QUIET)


def test_backend_readiness_keeps_the_first_observation() -> None:
    state = _state()

    mark_backend_ready(state, 4.0)
    mark_backend_ready(state, 9.0)

    assert state.backend_ready_ts == 4.0


def test_bound_log_marks_backend_ready() -> None:
    state = _state()

    _apply_broker_log_binding_to_state(
        state,
        binding=BrokerLogBinding(log_path=Path("/tmp/pi-session.jsonl"), session_id="sess-1"),
        seed=BrokerLogSeed(log_offset=120, pending_calls=set(), idle=True),
        now_ts=3.0,
    )

    assert state.backend_ready_ts == 3.0


def _receipt(text: str, timestamp_ms: int) -> tuple[str, int]:
    return hashlib.sha256(text.encode("utf-8")).hexdigest(), timestamp_ms


def test_pi_receipt_holds_first_turn_without_any_log_or_working_indicator() -> None:
    state = _state()
    _run_handler(state, "send", {"text": "第一条 prompt\nline two", "send_id": "receipt-1"})
    # Discovery may learn readiness after the event was received. Acceptance
    # still dominates that later quiet-window anchor.
    apply_pi_prompt_receipt(state, _receipt("第一条 prompt\nline two", 10001))
    mark_backend_ready(state, 12.0)

    assert state.log_path is None
    assert state.last_turn_activity_ts == 10.0
    assert state.send_latch_accepted is True
    assert not _can_settle(state, 100.0)
    _close_turn_state(state)
    assert state.send_verdict is None
    assert state.send_latch_accepted is False
    assert state.send_latch_text_sha256 is None


@pytest.mark.parametrize("receipt", [None, _receipt("same text", 9999), _receipt("different text", 10001)])
def test_old_identical_or_mismatched_pi_receipt_does_not_acknowledge_current_send(receipt) -> None:
    state = _state()
    _run_handler(state, "send", {"text": "same text", "send_id": "current"})
    apply_pi_prompt_receipt(state, receipt)

    assert state.send_latch_accepted is False
    _settle_latch(state, now_ts=14.0)
    assert state.send_verdict == _unconfirmed("current", 14.0)


def test_new_send_does_not_inherit_previous_acceptance_even_for_identical_text() -> None:
    state = _state()
    _run_handler(state, "send", {"text": "repeat", "send_id": "first"})
    receipt = _receipt("repeat", 10001)
    apply_pi_prompt_receipt(state, receipt)
    _close_turn_state(state)
    _run_handler(state, "send", {"text": "repeat", "send_id": "second"}, now=lambda: 20.0)
    apply_pi_prompt_receipt(state, receipt)

    assert state.send_latch_accepted is False
    _settle_latch(state, now_ts=24.0)
    assert state.send_verdict["send_id"] == "second"


def test_accepted_prompt_can_be_interrupted_without_an_undelivered_verdict() -> None:
    state = _state()
    _run_handler(state, "send", {"text": "prompt", "send_id": "interrupt"})
    apply_pi_prompt_receipt(state, _receipt("prompt", 10001))
    _mark_explicit_interrupt_request(state, 11.0)

    _settle_latch(state, now_ts=15.0)
    assert state.send_verdict is None
    assert state.last_interrupted_idle_ts == 15.0


@pytest.mark.parametrize("submission,busy", [({"text": "/command", "send_id": "slash"}, False), ({"text": "steer", "send_id": "steer"}, True), ({"text": "no id"}, False)])
def test_pi_receipt_only_matches_an_armed_idle_origin_latch(submission, busy) -> None:
    state = _state()
    state.busy = busy
    state.turn_open = busy
    _run_handler(state, "send", submission)
    apply_pi_prompt_receipt(state, _receipt(submission["text"], 10001))
    assert state.send_latch_accepted is False


@pytest.mark.parametrize("text", ["prompt\n", " \tprompt \r\n", "\ufeff\u00a0prompt\u3000", "\nfirst line\n  indented second line\n"])
def test_pi_receipt_matches_native_tui_outer_whitespace_trim(text) -> None:
    state = _state()
    _run_handler(state, "send", {"text": text, "send_id": "trimmed"})
    trimmed = text.strip(" \t\r\n\ufeff\u00a0\u3000")
    apply_pi_prompt_receipt(state, _receipt(trimmed, 10001))
    assert state.send_latch_accepted is True
    assert not _can_settle(state, 100.0)


def test_pi_digest_keeps_c0_record_separator_that_javascript_trim_preserves() -> None:
    state = _state()
    text = "\x1cprompt\x1c"
    _run_handler(state, "send", {"text": text, "send_id": "c0"})
    apply_pi_prompt_receipt(state, _receipt(text, 10001))
    assert state.send_latch_accepted is True


def test_transformed_pi_input_still_uses_working_indicator_fallback() -> None:
    state = _state()
    _run_handler(state, "send", {"text": "prompt", "send_id": "transformed"})
    apply_pi_prompt_receipt(state, _receipt("extension-expanded prompt", 10001))
    assert state.send_latch_accepted is False
    _update_busy_from_pty_text(state, "Working...", 10.1)
    assert not _can_settle(state, 100.0)
