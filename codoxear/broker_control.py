from __future__ import annotations

import re
import socket
import traceback
from collections.abc import Callable
from typing import Any

from codoxear.broker_turn_state import State
from codoxear.broker_turn_state import _clear_pi_error_probe
from codoxear.broker_turn_state import arm_send_latch
from codoxear.broker_turn_state import send_verdict_for_peer
from codoxear.broker_turn_state import _mark_explicit_interrupt_request
from codoxear.control_socket import handle_control_socket_connection as _handle_control_socket_connection
from codoxear.util import _send_socket_json_line
from codoxear.util import _socket_peer_disconnected


def _handle_broker_control_connection(
    conn: socket.socket,
    *,
    lock: Any,
    get_state: Callable[[], State | None],
    seq_bytes: Callable[[str], bytes],
    encode_enter: Callable[[], bytes],
    write_all: Callable[[int, bytes], None],
    inject: Callable[..., None],
    now: Callable[[], float],
    teardown_managed_process_group: Callable[[], None],
    update_codex_settings: Callable[..., dict[str, Any]] | None = None,
    set_session_name: Callable[..., dict[str, Any]] | None = None,
    probe_input_state: Callable[[], Any] | None = None,
) -> None:
    def state_handler(req: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        peer_schema = req.get("verdict_schema")
        with lock:
            st = get_state()
            if not st:
                return {"error": "no state"}, None
            return {
                "busy": st.busy,
                "queue_len": 0,
                "token": st.token,
                "interrupted_idle": (not st.busy) and st.last_interrupted_idle_ts > 0.0,
                "pi_thinking_command": bool(st.pi_thinking_command),
                "send_verdict": send_verdict_for_peer(
                    st,
                    peer_schema=peer_schema if type(peer_schema) is int else 0,
                ),
            }, None

    def tail_handler(_req: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        with lock:
            st = get_state()
            return {"tail": st.output_tail if st else ""}, None

    def send_handler(req: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        text = req.get("text")
        if not isinstance(text, str) or not text.strip():
            return {"error": "text required"}, None
        seq_raw = req.get("enter_seq")
        seq = seq_bytes(seq_raw) if isinstance(seq_raw, str) else encode_enter()
        raw_send_id = req.get("send_id")
        send_id = raw_send_id.strip() if isinstance(raw_send_id, str) else None
        if not isinstance(send_id, str) or re.fullmatch(r"[A-Za-z0-9._:-]{1,120}", send_id) is None:
            send_id = None
        sync_commit = bool(req.get("sync"))
        # Ask the backend-side bridge whether a blocking dialog owns the keyboard
        # *before* injecting: those keys would go to the dialog, not the agent
        # loop, and that is positive proof the submission was not delivered.
        # The probe runs outside the state lock; any failure means "unknown".
        ui_prompt_open = False
        if probe_input_state is not None and send_id is not None and not text.lstrip().startswith("/"):
            try:
                probed = probe_input_state()
            except Exception:
                probed = None
            ui_prompt_open = bool(getattr(probed, "ui_prompt_open", False))
        fd: int | None = None
        with lock:
            st = get_state()
            if not st:
                return {"error": "no state"}, None
            now_ts = now()
            prev_busy = st.busy
            prev_turn_open = st.turn_open
            prev_turn_has_completion_candidate = st.turn_has_completion_candidate
            prev_last_interrupt_hint_ts = st.last_interrupt_hint_ts
            prev_last_interrupt_request_ts = st.last_interrupt_request_ts
            prev_last_interrupted_idle_ts = st.last_interrupted_idle_ts
            prev_last_pi_error_probe_ts = st.last_pi_error_probe_ts
            prev_last_pi_retry_hint_ts = st.last_pi_retry_hint_ts
            prev_pi_retry_status_active = st.pi_retry_status_active
            prev_last_turn_activity_ts = st.last_turn_activity_ts
            prev_send_latch_log_off = st.send_latch_log_off
            prev_send_latch_activity_ts = st.send_latch_activity_ts
            prev_send_latch_id = st.send_latch_id
            prev_send_latch_text = st.send_latch_text
            prev_send_latch_text_sha256 = st.send_latch_text_sha256
            prev_send_latch_accepted = st.send_latch_accepted
            prev_send_latch_ui_prompt_at_send = st.send_latch_ui_prompt_at_send
            prev_send_latch_editor_probe_done = st.send_latch_editor_probe_done
            prev_send_verdict = dict(st.send_verdict) if isinstance(st.send_verdict, dict) else None
            arm_send_latch(
                st,
                send_id=send_id,
                text=text,
                prev_busy=prev_busy,
                prev_turn_open=prev_turn_open,
                ui_prompt_open=ui_prompt_open,
            )
            _clear_pi_error_probe(st)
            st.pending_calls.clear()
            st.busy = True
            st.turn_open = True
            st.send_latch_log_off = st.log_off
            if not prev_busy and not prev_turn_open:
                st.turn_has_completion_candidate = False
                st.last_interrupt_hint_ts = 0.0
                st.last_interrupt_request_ts = 0.0
                st.last_interrupted_idle_ts = 0.0
            if now_ts > st.last_turn_activity_ts:
                st.last_turn_activity_ts = now_ts
            st.send_latch_activity_ts = st.last_turn_activity_ts
            fd = st.pty_master_fd

        def restore_state_after_inject_failure() -> None:
            with lock:
                if get_state() is st:
                    st.busy = prev_busy
                    st.turn_open = prev_turn_open
                    st.turn_has_completion_candidate = prev_turn_has_completion_candidate
                    st.last_interrupt_hint_ts = prev_last_interrupt_hint_ts
                    st.last_interrupt_request_ts = prev_last_interrupt_request_ts
                    st.last_interrupted_idle_ts = prev_last_interrupted_idle_ts
                    st.last_pi_error_probe_ts = prev_last_pi_error_probe_ts
                    st.last_pi_retry_hint_ts = prev_last_pi_retry_hint_ts
                    st.pi_retry_status_active = prev_pi_retry_status_active
                    st.last_turn_activity_ts = prev_last_turn_activity_ts
                    st.send_latch_log_off = prev_send_latch_log_off
                    st.send_latch_activity_ts = prev_send_latch_activity_ts
                    st.send_latch_id = prev_send_latch_id
                    st.send_latch_text = prev_send_latch_text
                    st.send_latch_text_sha256 = prev_send_latch_text_sha256
                    st.send_latch_accepted = prev_send_latch_accepted
                    st.send_latch_ui_prompt_at_send = prev_send_latch_ui_prompt_at_send
                    st.send_latch_editor_probe_done = prev_send_latch_editor_probe_done
                    st.send_verdict = prev_send_verdict

        if sync_commit:
            if fd is None:
                restore_state_after_inject_failure()
                return {"error": "no pty", "commit_unknown": False}, None
            try:
                inject(fd, text=text, suffix=seq)
            except Exception as e:
                restore_state_after_inject_failure()
                return {"error": str(e), "commit_unknown": True}, None
            return {"queued": False, "queue_len": 0}, None

        def after_reply() -> None:
            if fd is None:
                restore_state_after_inject_failure()
                return
            try:
                inject(fd, text=text, suffix=seq)
            except Exception:
                restore_state_after_inject_failure()
                traceback.print_exc()

        return {"queued": False, "queue_len": 0}, after_reply

    def keys_handler(req: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        seq_raw = req.get("seq")
        if not isinstance(seq_raw, str) or not seq_raw:
            return {"error": "seq required"}, None
        b = seq_bytes(seq_raw)
        mark_interrupt = req.get("interrupt") is True and b == b"\x1b"
        fd: int | None = None
        with lock:
            st = get_state()
            if not st:
                return {"error": "no state"}, None
            fd = st.pty_master_fd
            resp = {"ok": True, "queued": False, "n": len(b), "key_queue_len": len(st.key_queue)}
        wrote_keys = False
        if fd is not None:
            try:
                write_all(fd, b)
                wrote_keys = True
            except Exception as e:
                return {"error": str(e), "queued": False, "n": 0, "key_queue_len": 0, "commit_unknown": True}, None
        if mark_interrupt and wrote_keys:
            with lock:
                if get_state() is st:
                    _mark_explicit_interrupt_request(st, now())
        return resp, None

    def settings_handler(req: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        if update_codex_settings is None:
            return {"error": "live settings unavailable"}, None
        model_raw = req.get("model")
        effort_raw = req.get("effort")
        model = model_raw.strip() if isinstance(model_raw, str) and model_raw.strip() else None
        effort = effort_raw.strip().lower() if isinstance(effort_raw, str) and effort_raw.strip() else None
        if bool(model) == bool(effort):
            return {"error": "exactly one of model or effort is required"}, None
        with lock:
            st = get_state()
            if not st:
                return {"error": "no state"}, None
            thread_id = str(st.session_id or "").strip()
        if not thread_id:
            return {"error": "Codex thread is not bound yet"}, None
        try:
            return update_codex_settings(thread_id=thread_id, model=model, effort=effort), None
        except Exception as exc:
            return {"error": str(exc)}, None

    def shutdown_handler(_req: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        return {"ok": True}, teardown_managed_process_group

    def name_handler(req: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        name_raw = req.get("name")
        if not isinstance(name_raw, str):
            return {"error": "name required"}, None
        thread_raw = req.get("thread_id")
        thread_id = thread_raw.strip() if isinstance(thread_raw, str) else ""
        # No stale-thread guard: the alias is a per-session name that follows the
        # session's live conversation across any rebind, so naming whatever the
        # broker is currently on is always correct. The backend hook reports the
        # thread it actually named so the server records the real identity.
        if set_session_name is None:
            return {"ok": False, "unsupported": True, "reason": "unsupported"}, None
        try:
            return set_session_name(name=name_raw, thread_id=thread_id), None
        except Exception as exc:
            return {"error": str(exc)}, None

    _handle_control_socket_connection(
        conn,
        handlers={
            "state": state_handler,
            "tail": tail_handler,
            "send": send_handler,
            "keys": keys_handler,
            "settings": settings_handler,
            "name": name_handler,
            "shutdown": shutdown_handler,
        },
        send_json_line=_send_socket_json_line,
        socket_peer_disconnected=_socket_peer_disconnected,
    )
