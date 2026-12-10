from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from codoxear.agent_backend import get_agent_backend
from codoxear.cc_log import cc_apply_tool_result_to_pending as _cc_apply_tool_result_to_pending
from codoxear.cc_log import cc_assistant_is_final_turn_end as _cc_assistant_is_final_turn_end
from codoxear.cc_log import cc_assistant_pending_tool_use_ids as _cc_assistant_pending_tool_use_ids
from codoxear.cc_log import cc_assistant_text as _cc_assistant_text
from codoxear.cc_log import cc_assistant_thinking_count as _cc_assistant_thinking_count
from codoxear.cc_log import cc_assistant_tool_use_count as _cc_assistant_tool_use_count
from codoxear.cc_log import cc_is_turn_end as _cc_is_turn_end
from codoxear.cc_log import cc_message_role as _cc_message_role
from codoxear.cc_log import cc_user_text as _cc_user_text
from codoxear.pi_log import PiPendingToolCallId as _PiPendingToolCallId
from codoxear.pi_log import pi_apply_assistant_tool_calls_to_pending as _pi_apply_assistant_tool_calls_to_pending
from codoxear.pi_log import pi_apply_tool_result_to_pending as _pi_apply_tool_result_to_pending
from codoxear.pi_log import pi_assistant_text as _pi_assistant_text
from codoxear.pi_log import pi_assistant_error_text as _pi_assistant_error_text
from codoxear.pi_log import pi_assistant_is_aborted_turn as _pi_assistant_is_aborted_turn
from codoxear.pi_log import pi_assistant_is_final_turn_end as _pi_assistant_is_final_turn_end
from codoxear.pi_log import pi_assistant_is_terminal_no_visible_response as _pi_assistant_is_terminal_no_visible_response
from codoxear.pi_log import pi_assistant_thinking_count as _pi_assistant_thinking_count
from codoxear.pi_log import pi_assistant_tool_use_count as _pi_assistant_tool_use_count
from codoxear.pi_log import pi_message_role as _pi_message_role
from codoxear.pi_log import pi_user_text as _pi_user_text


INTERRUPT_HINT_TAIL_MAX = 4096
_PI_PROGRESS_ACTIVE_SEQUENCE = "\x1b]9;4;3\x07"
# ECMAScript String.trim(), used by Pi's TUI before session.prompt(). Python's
# default strip() differs (notably FEFF and the C0 record separators).
_PI_TUI_TRIM_CHARS = "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"

_ANSI_OSC_RE = re.compile("\x1B\\][^\x07]*(?:\x07|\x1B\\\\)")
_ANSI_CSI_RE = re.compile("\x1B(?:[@-Z\\\\-_]|\\[[0-?]*[ -/]*[@-~])")
_PI_RETRY_STATUS_RE = re.compile(r"Retrying \(\d+/\d+\) in \d+s\.\.\. \([^\r\n]{0,48} to cancel\)", re.IGNORECASE)


def _codex_error_affects_turn_status(payload: dict[str, Any]) -> bool:
    info = payload.get("codex_error_info")
    if info == "thread_rollback_failed":
        return False
    return not (isinstance(info, dict) and "thread_rollback_failed" in info)


def _strip_ansi(text: str) -> str:
    return _ANSI_CSI_RE.sub("", _ANSI_OSC_RE.sub("", text))


def _hint_seen_in_new_text(*, tail: str, cleaned: str, phrase: str) -> bool:
    low_cleaned = cleaned.lower()
    low_phrase = phrase.lower()
    if low_phrase in low_cleaned:
        return True
    overlap = max(len(low_phrase) - 1, 0)
    if overlap <= 0:
        return False
    stitched = tail[-overlap:].lower() + low_cleaned
    pos = stitched.find(low_phrase)
    if pos < 0:
        return False
    return (pos + len(low_phrase)) > overlap


def _interrupt_hint_seen_in_new_text(*, tail: str, cleaned: str) -> bool:
    return _hint_seen_in_new_text(tail=tail, cleaned=cleaned, phrase="esc to interrupt")


def _compacting_hint_seen_in_new_text(*, tail: str, cleaned: str) -> bool:
    return (
        _hint_seen_in_new_text(tail=tail, cleaned=cleaned, phrase="compacting context")
        or _hint_seen_in_new_text(tail=tail, cleaned=cleaned, phrase="compacting conversation")
    )


def _pi_retry_hint_seen_in_new_text(*, tail: str, cleaned: str) -> bool:
    stitched = tail[-160:] + cleaned
    return _PI_RETRY_STATUS_RE.search(stitched) is not None


def _pi_working_hint_seen_in_new_text(*, tail: str, cleaned: str, raw: str) -> bool:
    return _PI_PROGRESS_ACTIVE_SEQUENCE in raw or _hint_seen_in_new_text(tail=tail, cleaned=cleaned, phrase="Working...")


def _update_busy_from_pty_text(st: "State", text: str, now_ts: float) -> None:
    cleaned = _strip_ansi(text)
    tail = st.interrupt_hint_tail
    if _pi_working_hint_seen_in_new_text(tail=tail, cleaned=cleaned, raw=text):
        # A retry attempt has left backoff and started a new request. Retire the
        # prior error probe; a failing attempt will persist a fresh error row.
        _clear_pi_error_probe(st)
        # Pi renders its working indicator only while it is processing a
        # request, so the indicator is positive evidence that the backend read
        # and accepted the submitted prompt. The log cannot supply that evidence
        # for a fresh session: Pi buffers every entry until its first assistant
        # message and only then writes the session file, so a first prompt whose
        # first assistant row takes longer than the quiet window would otherwise
        # be judged undelivered while Pi is demonstrably at work.
        st.busy = True
        _note_backend_turn_activity(st, now_ts)
    if not cleaned:
        return
    st.interrupt_hint_tail = (st.interrupt_hint_tail + cleaned)[-st.interrupt_hint_tail_max :]
    if _pi_retry_hint_seen_in_new_text(tail=tail, cleaned=cleaned):
        # Pi's JSONL error row is identical for retryable and terminal failures.
        # The TUI supplies the missing positive discriminator during backoff.
        st.pi_retry_status_active = True
        st.last_pi_retry_hint_ts = now_ts
    if _interrupt_hint_seen_in_new_text(tail=tail, cleaned=cleaned):
        st.busy = True
        st.last_interrupt_hint_ts = now_ts
        _note_backend_turn_activity(st, now_ts)
        return
    if _compacting_hint_seen_in_new_text(tail=tail, cleaned=cleaned):
        st.busy = True
        _note_backend_turn_activity(st, now_ts)
        return


def _response_call_started(payload: dict[str, Any]) -> str | None:
    t = payload.get("type")
    if t not in ("function_call", "custom_tool_call"):
        return None
    call_id = payload.get("call_id")
    return call_id if isinstance(call_id, str) and call_id else None


def _response_call_finished(payload: dict[str, Any]) -> str | None:
    t = payload.get("type")
    if t not in ("function_call_output", "custom_tool_call_output"):
        return None
    call_id = payload.get("call_id")
    return call_id if isinstance(call_id, str) and call_id else None


def _note_backend_turn_activity(st: "State", now_ts: float) -> None:
    """Record backend-originated turn activity (a log row or a TUI status hint).

    Send arming also stamps ``last_turn_activity_ts``, so the timestamp alone
    cannot distinguish backend work from the broker's own send-time mark; this
    flag can. The extended first-send quiet window applies only while this
    process has never observed the backend produce turn activity.
    """
    st.backend_turn_activity_seen = True
    if now_ts > st.last_turn_activity_ts:
        st.last_turn_activity_ts = now_ts


def send_latch_window_start_ts(st: "State") -> float | None:
    """Return when the armed send latch's quiet window starts, or None.

    A send injected before the backend is ready to read input has not been
    offered to the backend at all: it waits in the PTY's input buffer (or is
    consumed by a pre-startup gate) while the process boots. Silence before
    readiness therefore says nothing about that prompt, so the window starts no
    earlier than the first observed readiness.
    """
    if st.send_latch_activity_ts is None:
        return None
    return max(st.send_latch_activity_ts, st.backend_ready_ts)


def mark_backend_ready(st: "State", now_ts: float) -> None:
    """Record the first moment the backend was observed able to read input."""
    if st.backend_ready_ts <= 0.0:
        st.backend_ready_ts = now_ts


def latch_quiet_seconds(
    st: "State",
    *,
    busy_quiet_seconds: float,
    first_send_quiet_seconds: float | None = None,
) -> float:
    """How long an armed send latch may stay silent before it is judged.

    A first prompt's cold preflight (provider/auth/model resolution, attachment
    reads) produces zero turn-activity evidence until it finishes: the bridge
    receipt, the Working indicator, and the first persisted rows all post-date
    it. Measured live at 1.8-3.3s, this straddles the normal quiet window, so a
    process that has never shown backend turn activity waits longer before it
    judges its first send at all.

    This window is a *judging* delay, never proof of anything: the verdict
    itself needs positive evidence (see ``undelivered_evidence``).
    """
    quiet_seconds = busy_quiet_seconds
    if st.send_latch_id and not st.backend_turn_activity_seen and first_send_quiet_seconds is not None:
        quiet_seconds = max(quiet_seconds, first_send_quiet_seconds)
    return quiet_seconds


def _should_clear_busy_state(
    st: "State",
    now_ts: float,
    *,
    busy_quiet_seconds: float,
    busy_interrupt_grace_seconds: float,
    first_send_quiet_seconds: float | None = None,
) -> bool:
    if not st.busy:
        return False
    quiet_seconds = latch_quiet_seconds(
        st,
        busy_quiet_seconds=busy_quiet_seconds,
        first_send_quiet_seconds=first_send_quiet_seconds,
    )
    if st.last_pi_error_probe_ts > 0.0:
        if st.pi_retry_status_active:
            return False
        # Pi renders the retry status immediately after persisting the failed
        # assistant row. Once the quiet window passes without that status, the
        # TUI has settled back at its editor after a terminal failure.
        return (now_ts - st.last_pi_error_probe_ts) >= busy_quiet_seconds
    if st.pending_calls:
        return False
    latch_start_ts = send_latch_window_start_ts(st)
    quiet_since_ts = st.last_turn_activity_ts
    if latch_start_ts is not None and latch_start_ts > quiet_since_ts:
        # The submission predates backend readiness, so the pre-readiness quiet
        # spell carries no information about it.
        quiet_since_ts = latch_start_ts
    if st.turn_open and (not st.turn_has_completion_candidate):
        if st.last_interrupt_request_ts <= 0.0:
            if latch_start_ts is not None:
                # Turn-aware latch: only rows the reducer treats as turn
                # activity (they bump last_turn_activity_ts) prove the
                # predicted turn exists. Non-turn rows such as Pi
                # model_change / thinking_level_change grow the log without
                # opening a turn and must not hold the latch forever.
                if st.send_latch_accepted or st.last_turn_activity_ts > latch_start_ts:
                    return False
            elif st.send_latch_log_off is None or st.log_off != st.send_latch_log_off:
                return False
        elif (now_ts - st.last_interrupt_request_ts) < busy_interrupt_grace_seconds:
            return False
    if st.last_interrupt_hint_ts > 0.0 and (now_ts - st.last_interrupt_hint_ts) < busy_interrupt_grace_seconds:
        return False
    if quiet_since_ts <= 0.0:
        return False
    return (now_ts - quiet_since_ts) >= quiet_seconds


def _mark_explicit_interrupt_request(st: "State", now_ts: float) -> None:
    st.last_interrupt_request_ts = now_ts
    st.last_interrupted_idle_ts = 0.0
    # Esc cancels Pi's backoff. The old retry frame must not keep the error
    # probe busy after the user has explicitly ended that retry wait.
    st.pi_retry_status_active = False
    if now_ts > st.last_turn_activity_ts:
        st.last_turn_activity_ts = now_ts


def _clear_pi_error_probe(st: "State") -> None:
    st.last_pi_error_probe_ts = 0.0
    st.last_pi_retry_hint_ts = 0.0
    st.pi_retry_status_active = False


def arm_send_latch(
    st: "State",
    *,
    send_id: str | None,
    text: str,
    prev_busy: bool,
    prev_turn_open: bool,
    ui_prompt_open: bool = False,
) -> None:
    """Associate an idle-origin prompt with the broker's send-latch verdict.

    The caller has already validated ``send_id`` at the control boundary. A
    published verdict deliberately survives later sends: the browser matches
    it by id, and a new verdict replaces it only when its own latch settles.

    ``ui_prompt_open`` is the bridge's answer at injection time: a blocking
    ``ctx.ui`` prompt owns the keyboard, so the keys this send injects go to
    that dialog instead of the agent loop. That is positive proof the
    submission was not delivered, and it must be captured now because the
    dialog may be closed by the time the latch is judged.
    """
    st.send_latch_accepted = False
    st.send_latch_text_sha256 = None
    st.send_latch_editor_probe_done = False
    if (
        get_agent_backend(st.agent_backend or "codex").capabilities.send_verdict_arms
        and isinstance(send_id, str)
        and bool(send_id)
        and not prev_busy
        and not prev_turn_open
        and not text.lstrip().startswith("/")
    ):
        st.send_latch_id = send_id
        st.send_latch_text = text
        st.send_latch_ui_prompt_at_send = bool(ui_prompt_open)
        # This digest is consumed only by the Pi receipt path. Preserve inner
        # whitespace; normalize only the outer whitespace Pi's TUI trims.
        st.send_latch_text_sha256 = hashlib.sha256(text.strip(_PI_TUI_TRIM_CHARS).encode("utf-8")).hexdigest()
    else:
        st.send_latch_id = None
        st.send_latch_text = ""
        st.send_latch_ui_prompt_at_send = False


def apply_pi_prompt_receipt(st: "State", receipt: tuple[str, int] | None) -> None:
    """Acknowledge only the current idle-origin exact-text submission.

    Pi's user message_start means the agent loop ingested the prompt, not that
    the provider answered or the log persisted it. Beyond Pi's native outer
    whitespace trim, input transforms can change the digest; those sends
    retain the existing PTY/log fallback. Event time, not file mtime or poll
    time, rejects an older receipt for identical text.
    Pi timestamps have millisecond precision, so compare in that same domain.
    """
    if receipt is None or not st.send_latch_id or st.send_latch_activity_ts is None:
        return
    digest, timestamp_ms = receipt
    if digest != st.send_latch_text_sha256 or timestamp_ms < int(st.send_latch_activity_ts * 1000):
        return
    st.send_latch_accepted = True


# Verdict reasons that are positive proof the submission never reached the
# backend's agent loop. Anything else (silence) is not a delivery claim.
UNDELIVERED_UI_PROMPT = "ui_prompt"
UNDELIVERED_EDITOR_HOLDS_TEXT = "editor_holds_text"
_UNVERIFIED_SILENCE = "silence"


def _normalize_probe_text(text: str) -> str:
    return " ".join(text.split())


def editor_still_holds_text(editor_text: str, sent_text: str) -> bool:
    """Whether Pi's input editor still holds exactly the prompt this send injected.

    A real submit clears Pi's editor, so the text still sitting there after the
    quiet window proves the submission never happened. The comparison ignores
    whitespace layout only (a paste reflows lines); it requires the editor to
    hold *this* text and nothing else, because containment would make a short
    prompt ("ok") match the user's next, longer draft and turn it into a false
    verdict. Anything the comparison cannot confirm is simply not evidence.
    """
    sent = _normalize_probe_text(sent_text)
    if not sent:
        return False
    return _normalize_probe_text(editor_text) == sent


def silence_reason(editor_text: str | None) -> str:
    """What a silence-only judgement learned, as one short reason string.

    This is the *diagnostic* half of an ``unconfirmed`` verdict and rides the
    same listing row, so nothing has to be written to the broker's stderr — a
    terminal-owned broker shares its screen with the backend's TUI, where a raw
    log line paints over the editor.
    """
    if editor_text is None:
        return _UNVERIFIED_SILENCE
    if not editor_text.strip():
        return f"{_UNVERIFIED_SILENCE}:editor-empty"
    return f"{_UNVERIFIED_SILENCE}:editor-other"


def undelivered_evidence(st: "State", *, editor_text: str | None) -> str | None:
    """Positive proof the armed send was not delivered, or ``None``.

    Silence is never evidence: a backend that is still in cold preflight
    (provider/auth/model resolution, ``before_agent_start`` hooks) produces the
    same absence as a backend that never read the prompt, and the preflight
    latency is unbounded. Only the two facts below distinguish them.
    """
    if not st.send_latch_id:
        return None
    if st.send_latch_ui_prompt_at_send:
        return UNDELIVERED_UI_PROMPT
    if editor_text is not None and editor_still_holds_text(editor_text, st.send_latch_text):
        return UNDELIVERED_EDITOR_HOLDS_TEXT
    return None


SEND_VERDICT_SCHEMA = 2

# The only two facts that prove a submission never reached the agent loop.
DELIVERY_PROOF_REASONS = frozenset({UNDELIVERED_UI_PROMPT, UNDELIVERED_EDITOR_HOLDS_TEXT})


def send_verdict_for_peer(st: "State", *, peer_schema: int) -> dict[str, Any] | None:
    """The delivery claim this peer can act on without misreading it.

    Schema 1 peers know only ``undelivered`` and retract the browser's prompt on
    it, so an unverified judgement must not be published to them at all: silence
    then reaches the browser as no verdict, which is the old behaviour minus the
    false retraction. A verified ``undelivered`` is safe for both schemas.
    """
    verdict = st.send_verdict if isinstance(st.send_verdict, dict) else None
    if verdict is None:
        return None
    out = dict(verdict)
    verified = out.get("verdict") == "undelivered" and out.get("reason") in DELIVERY_PROOF_REASONS
    if not verified and int(peer_schema or 0) < SEND_VERDICT_SCHEMA:
        return None
    return out


def _mark_busy_state_idle(st: "State", now_ts: float, *, editor_text: str | None = None) -> None:
    interrupted_idle = st.turn_open and st.last_interrupt_request_ts > 0.0
    terminal_error_idle = st.turn_open and st.last_pi_error_probe_ts > 0.0 and not st.pi_retry_status_active
    latch_start_ts = send_latch_window_start_ts(st)
    latch_settled_idle = (
        st.turn_open
        and not st.turn_has_completion_candidate
        and not st.send_latch_accepted
        and latch_start_ts is not None
        and st.last_turn_activity_ts <= latch_start_ts
    )
    if latch_settled_idle and isinstance(st.send_latch_id, str) and st.send_latch_id:
        # One policy, one place: the injection-time dialog fact lives on the
        # latch and the editor reading is the caller's raw probe output.
        proof = undelivered_evidence(st, editor_text=editor_text)
        # The latch settled with zero turn evidence since the send. That is a
        # statement about what this broker has seen, not about what the backend
        # did: publish the claim it can support. Only positive proof of
        # non-delivery may ask the browser to take the prompt back.
        st.send_verdict = {
            "send_id": st.send_latch_id,
            "verdict": "undelivered" if proof else "unconfirmed",
            "reason": proof or silence_reason(editor_text),
            "ts": now_ts,
        }
    st.busy = False
    st.turn_open = False
    st.turn_has_completion_candidate = False
    st.last_turn_activity_ts = 0.0
    st.last_interrupt_hint_ts = 0.0
    st.last_interrupt_request_ts = 0.0
    _clear_pi_error_probe(st)
    # ``interrupted_idle`` is the control protocol's established override for
    # a non-final log tail whose live PTY has nevertheless settled. A terminal
    # Pi error has the same projection need as an explicit interrupt. So does
    # a send latch that settled with zero turn rows since the send (Pi /model,
    # /effort, /reload): the backend processed the input without opening a
    # turn, so the TUI sits at its editor while the log tail may still be
    # non-final from an earlier errored turn.
    st.last_interrupted_idle_ts = now_ts if interrupted_idle or terminal_error_idle or latch_settled_idle else 0.0
    # One armed latch can publish at most one verdict; any idle transition
    # retires its receipt correlation too.
    st.send_latch_id = None
    st.send_latch_text = ""
    st.send_latch_text_sha256 = None
    st.send_latch_accepted = False
    st.send_latch_ui_prompt_at_send = False
    st.send_latch_editor_probe_done = False


def _reopen_turn_on_activity(st: "State") -> None:
    if st.turn_open:
        return
    st.turn_open = True
    st.turn_has_completion_candidate = False


def _close_turn_state(st: "State") -> None:
    st.pending_calls.clear()
    st.busy = False
    st.turn_open = False
    st.turn_has_completion_candidate = False
    st.last_interrupt_hint_ts = 0.0
    st.last_interrupt_request_ts = 0.0
    _clear_pi_error_probe(st)
    st.last_interrupted_idle_ts = 0.0
    st.last_turn_activity_ts = 0.0
    st.send_latch_id = None
    st.send_latch_text = ""
    st.send_latch_text_sha256 = None
    st.send_latch_accepted = False
    st.send_latch_ui_prompt_at_send = False
    st.send_latch_editor_probe_done = False


def _apply_rollout_obj_to_state(st: "State", obj: dict[str, Any], now_ts: float) -> None:
    """Reduce one backend-native log row into the broker's mutable turn state.

    Args:
        st: Current broker ``State``; its busy/turn flags, pending tool calls,
            interruption markers, and activity timestamps are updated in place.
        obj: One decoded Codex, Pi, or Claude Code rollout-log object.
        now_ts: Timestamp assigned to activity observed in this row.

    Returns:
        ``None``. Invalid ``event_msg`` or ``response_item`` payloads raise
        ``ValueError`` rather than producing an ambiguous state transition.
    """
    typ = obj.get("type")

    if typ == "event_msg":
        payload = obj.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("invalid rollout event_msg payload")
        ev_type = payload.get("type")
        if ev_type == "user_message":
            msg = payload.get("message")
            if isinstance(msg, str) and msg.strip():
                st.pending_calls.clear()
                st.busy = True
                st.turn_open = True
                st.turn_has_completion_candidate = False
                st.last_interrupt_hint_ts = 0.0
                st.last_interrupt_request_ts = 0.0
                st.last_interrupted_idle_ts = 0.0
                _note_backend_turn_activity(st, now_ts)
            return
        if ev_type in ("turn_aborted", "thread_rolled_back"):
            _close_turn_state(st)
            return
        if ev_type in ("task_complete", "turn_complete"):
            _close_turn_state(st)
            return
        if ev_type == "error":
            if _codex_error_affects_turn_status(payload):
                _close_turn_state(st)
            return
        if ev_type == "agent_message":
            msg = payload.get("message")
            if isinstance(msg, str) and msg.strip() and st.turn_open:
                st.turn_has_completion_candidate = True
            st.busy = True
            _note_backend_turn_activity(st, now_ts)
            return
        if ev_type == "agent_reasoning":
            _reopen_turn_on_activity(st)
            if st.turn_open:
                st.turn_has_completion_candidate = False
            st.busy = True
            _note_backend_turn_activity(st, now_ts)
            return
        if ev_type == "token_count" and st.busy:
            _note_backend_turn_activity(st, now_ts)
            return
        return

    if typ == "message":
        user_text = _pi_user_text(obj)
        if isinstance(user_text, str) and user_text:
            _clear_pi_error_probe(st)
            st.pending_calls.clear()
            st.busy = True
            st.turn_open = True
            st.turn_has_completion_candidate = False
            st.last_interrupt_hint_ts = 0.0
            st.last_interrupt_request_ts = 0.0
            st.last_interrupted_idle_ts = 0.0
            _note_backend_turn_activity(st, now_ts)
            return

        role = _pi_message_role(obj)
        has_text = bool(_pi_assistant_text(obj))
        thinking_count = _pi_assistant_thinking_count(obj)
        tool_count = _pi_assistant_tool_use_count(obj)
        is_tool_result = role == "toolResult"

        if role == "assistant" and _pi_assistant_is_aborted_turn(obj):
            _close_turn_state(st)
            return

        if _pi_assistant_error_text(obj) and role == "assistant":
            # A Pi error row can precede its automatic retry and carries no
            # terminal/retry discriminator. It is turn activity, never a
            # close; clear stale calls from the failed request before retrying.
            st.pending_calls.clear()
            _reopen_turn_on_activity(st)
            if st.turn_open:
                st.turn_has_completion_candidate = False
            st.busy = True
            _note_backend_turn_activity(st, now_ts)
            st.last_pi_error_probe_ts = now_ts
            return

        if role == "assistant" and _pi_assistant_is_terminal_no_visible_response(obj):
            _close_turn_state(st)
            return

        if is_tool_result:
            _pi_apply_tool_result_to_pending(obj, st.pending_calls)

        if tool_count > 0:
            _pi_apply_assistant_tool_calls_to_pending(obj, st.pending_calls)

        if has_text and role == "assistant" and _pi_assistant_is_final_turn_end(obj):
            _close_turn_state(st)
            return

        if is_tool_result or tool_count > 0 or thinking_count > 0:
            _clear_pi_error_probe(st)
            _reopen_turn_on_activity(st)
            if st.turn_open:
                st.turn_has_completion_candidate = False
            st.busy = True
            _note_backend_turn_activity(st, now_ts)
            return

        return

    if typ == "user":
        user_text = _cc_user_text(obj)
        if isinstance(user_text, str) and user_text:
            st.pending_calls.clear()
            st.busy = True
            st.turn_open = True
            st.turn_has_completion_candidate = False
            st.last_interrupt_hint_ts = 0.0
            st.last_interrupt_request_ts = 0.0
            st.last_interrupted_idle_ts = 0.0
            _note_backend_turn_activity(st, now_ts)
            return
        if _cc_message_role(obj) == "toolResult":
            _cc_apply_tool_result_to_pending(obj, st.pending_calls)
            _reopen_turn_on_activity(st)
            if st.turn_open:
                st.turn_has_completion_candidate = False
            st.busy = True
            _note_backend_turn_activity(st, now_ts)
            return
        return

    if typ == "assistant":
        from .cc_log import cc_assistant_is_api_error
        has_text = bool(_cc_assistant_text(obj))
        thinking_count = _cc_assistant_thinking_count(obj)
        tool_count = _cc_assistant_tool_use_count(obj)
        if cc_assistant_is_api_error(obj):
            _close_turn_state(st)
            return
        if has_text and _cc_assistant_is_final_turn_end(obj):
            if st.pending_calls:
                _reopen_turn_on_activity(st)
                if st.turn_open:
                    st.turn_has_completion_candidate = False
                st.busy = True
                _note_backend_turn_activity(st, now_ts)
                return
            _close_turn_state(st)
            return
        if tool_count > 0 or thinking_count > 0:
            if tool_count > 0:
                st.pending_calls.update(_cc_assistant_pending_tool_use_ids(obj))
            _reopen_turn_on_activity(st)
            if st.turn_open:
                st.turn_has_completion_candidate = False
            st.busy = True
            _note_backend_turn_activity(st, now_ts)
            return
        if has_text:
            if st.turn_open:
                st.turn_has_completion_candidate = True
            st.busy = True
            _note_backend_turn_activity(st, now_ts)
            return
        return

    if typ == "system" and _cc_is_turn_end(obj):
        if st.pending_calls:
            _reopen_turn_on_activity(st)
            if st.turn_open:
                st.turn_has_completion_candidate = False
            st.busy = True
            _note_backend_turn_activity(st, now_ts)
            return
        _close_turn_state(st)
        return

    if typ != "response_item":
        return
    payload = obj.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("invalid rollout response_item payload")

    started = _response_call_started(payload)
    if started is not None:
        st.pending_calls.add(started)
        _reopen_turn_on_activity(st)
        if st.turn_open:
            st.turn_has_completion_candidate = False
        st.busy = True
        _note_backend_turn_activity(st, now_ts)
        return

    finished = _response_call_finished(payload)
    if finished is not None:
        st.pending_calls.discard(finished)
        _reopen_turn_on_activity(st)
        if st.turn_open:
            st.turn_has_completion_candidate = False
        st.busy = True
        _note_backend_turn_activity(st, now_ts)
        return

    item_type = payload.get("type")
    role = payload.get("role")
    if item_type in (
        "reasoning",
        "function_call",
        "function_call_output",
        "custom_tool_call",
        "custom_tool_call_output",
        "web_search_call",
        "local_shell_call",
    ):
        _reopen_turn_on_activity(st)
        if st.turn_open:
            st.turn_has_completion_candidate = False
        st.busy = True
        _note_backend_turn_activity(st, now_ts)
        return
    if item_type == "message" and role == "assistant":
        content = payload.get("content")
        if not isinstance(content, list):
            raise ValueError("invalid assistant message content")
        has_text = any(
            isinstance(part, dict)
            and part.get("type") == "output_text"
            and isinstance(part.get("text"), str)
            and part.get("text")
            for part in content
        )
        if has_text and st.turn_open:
            st.turn_has_completion_candidate = True
        st.busy = True
        _note_backend_turn_activity(st, now_ts)
        return


@dataclass
class State:
    codex_pid: int
    pty_master_fd: int
    cwd: str
    start_ts: float
    codex_home: Path
    sessions_dir: Path
    log_path: Path | None = None
    session_id: str | None = None
    sock_path: Path | None = None
    busy: bool = False
    stdin_eof: bool = False
    key_queue: list[bytes] = field(default_factory=list)
    output_tail: str = ""
    output_tail_max: int = 256 * 1024
    shell_pre_exec_marker_seen: bool = False
    shell_pre_exec_marker_ts: float = 0.0
    shell_pre_exec_marker_tail: bytes = b""
    prelog_failure_recorded: bool = False
    log_off: int = 0
    send_latch_log_off: int | None = None
    send_latch_activity_ts: float | None = None
    send_latch_id: str | None = None
    # The committed text this send injected (attachment prefix included). Used
    # only to compare against Pi's live editor content: text still there after
    # the quiet window proves the submission never happened.
    send_latch_text: str = ""
    send_latch_text_sha256: str | None = None
    # A blocking ``ctx.ui`` prompt owned the keyboard when this send was
    # injected, so the injected keys went to that dialog instead of the agent
    # loop. Positive proof of non-delivery, captured at injection time because
    # the dialog may be closed long before the latch is judged.
    send_latch_ui_prompt_at_send: bool = False
    # The editor probe is asked at most once per latch, after the quiet window
    # has already elapsed, so a slow preflight costs no repeated RPCs.
    send_latch_editor_probe_done: bool = False
    send_latch_accepted: bool = False
    # First moment the backend was observed able to read input (a bound log, or
    # Pi's live bridge marker written from session_start). 0.0 means "never".
    backend_ready_ts: float = 0.0
    # This process has observed at least one backend-originated turn-activity
    # signal (log row or TUI status hint). Never reset: Pi's cold preflight is
    # per-process, so only the first send needs the extended quiet window.
    backend_turn_activity_seen: bool = False
    send_verdict: dict[str, Any] | None = None
    last_local_input_ts: float = 0.0
    last_turn_activity_ts: float = 0.0
    last_interrupt_hint_ts: float = 0.0
    last_interrupt_request_ts: float = 0.0
    last_interrupted_idle_ts: float = 0.0
    last_pi_error_probe_ts: float = 0.0
    last_pi_retry_hint_ts: float = 0.0
    pi_retry_status_active: bool = False
    pending_calls: set[str | _PiPendingToolCallId] = field(default_factory=set)
    turn_open: bool = False
    turn_has_completion_candidate: bool = False
    interrupt_hint_tail: str = ""
    interrupt_hint_tail_max: int = INTERRUPT_HINT_TAIL_MAX
    detach_trigger_tail: str = ""
    detach_trigger_tail_max: int = 8192
    token: dict[str, Any] | None = None
    pi_thinking_command: bool = False
    # Normalized backend id (``pi`` / ``codex`` / ``cc``), so the shared log
    # reducer can interpret backend-specific session-name rows.
    agent_backend: str = ""
    # Live session-title control: true when this backend process exposes a
    # mechanism the broker can drive right now (bridge socket, typed app-server
    # method, or a native command the TUI accepts).
    session_name_control: bool = False
    # The backend's own recorded session name, observed from its transcript or
    # app-server. Never authoritative; the codoxear alias store is.
    backend_session_name: str = ""
    # A rename that cannot be written immediately (a busy Claude Code turn) is
    # held here and applied at the next idle settle.
    pending_session_name: str | None = None
    pending_session_name_ts: float = 0.0
    slash_commands: list[dict[str, str]] = field(default_factory=list)
    declared_log_path: Path | None = None
    last_rollout_path: Path | None = None
    model_provider: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    live_run_settings: dict[str, str] | None = None
    last_detected_rollout_path: Path | None = None
    ignored_rollout_paths: set[Path] = field(default_factory=set)
    known_rollout_paths: set[Path] = field(default_factory=set)
    resume_session_id: str | None = None
