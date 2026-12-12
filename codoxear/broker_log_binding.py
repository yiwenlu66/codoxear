from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from codoxear.agent_backend import get_agent_backend, normalize_agent_backend
from codoxear.broker_turn_state import State
from codoxear.broker_turn_state import _clear_pi_error_probe
from codoxear.broker_turn_state import _close_turn_state
from codoxear.broker_turn_state import mark_backend_ready
from codoxear.pi_log import PiPendingToolCallId as _PiPendingToolCallId
from codoxear.pi_log import pi_complete_jsonl_offset_before as _pi_complete_jsonl_offset_before
from codoxear.pi_log import pi_current_turn_ends_in_error_before as _pi_current_turn_ends_in_error_before
from codoxear.pi_log import pi_current_turn_state_before as _pi_current_turn_state_before
from codoxear.util import _paths_match
from codoxear.util import read_session_meta_payload as _read_session_meta_payload


@dataclass(frozen=True)
class BrokerLogBinding:
    log_path: Path
    session_id: str


@dataclass(frozen=True)
class BrokerLogSeed:
    log_offset: int
    pending_calls: set[str | _PiPendingToolCallId]
    idle: bool | None
    pi_error_pending: bool = False


@dataclass(frozen=True)
class BrokerLogStateApplyResult:
    have_sock: bool
    previous_log_path: Path | None


def _resolve_broker_log_binding(
    *,
    log_path: Path,
    sessions_dir: Path,
    agent_backend: str,
    session_id_from_rollout_path: Callable[[Path], str | None],
) -> BrokerLogBinding | None:
    backend = normalize_agent_backend(agent_backend)
    try:
        lp = log_path.resolve()
    except Exception:
        lp = log_path
    try:
        lp.resolve().relative_to(sessions_dir.resolve())
    except Exception:
        return None
    adapter = get_agent_backend(backend)
    if not adapter.is_broker_log_filename(lp):
        return None

    payload = _read_session_meta_payload(lp, agent_backend=backend, timeout_s=1.5)
    if not payload:
        return None
    sid = payload.get("id")
    if not isinstance(sid, str) or not sid:
        sid = session_id_from_rollout_path(lp)
        if sid is None:
            raise RuntimeError(f"unable to determine session_id from rollout filename: {lp}")
    if not sid:
        return None
    return BrokerLogBinding(log_path=lp, session_id=sid)


def _seed_broker_log_state(*, log_path: Path, agent_backend: str) -> BrokerLogSeed:
    backend = normalize_agent_backend(agent_backend)
    try:
        log_size = int(log_path.stat().st_size)
    except Exception:
        log_size = 0
    return get_agent_backend(backend).seed_broker_log_state(log_path, log_size)


def _apply_broker_log_binding_to_state(
    st: State,
    *,
    binding: BrokerLogBinding,
    seed: BrokerLogSeed,
    now_ts: float,
) -> BrokerLogStateApplyResult | None:
    lp = binding.log_path
    last = st.last_rollout_path
    if last is not None and _paths_match(last, lp):
        return None
    st.last_rollout_path = lp
    have_sock = st.sock_path is not None
    prev_lp = st.log_path
    # A send latch that produced no log activity (no growth, no pending calls,
    # no completion candidate) predicts a turn that never existed. The latch
    # belongs to the previous log, so a binding switch must not carry it
    # forward: when the new log's seed shows no open turn either, close the
    # turn state instead of leaving a permanently latched busy.
    latch_only = bool(
        prev_lp is not None
        and not _paths_match(prev_lp, lp)
        and st.send_latch_log_off is not None
        and st.log_off == st.send_latch_log_off
        and not st.pending_calls
        and not st.turn_has_completion_candidate
    )
    if prev_lp is None or not _paths_match(prev_lp, lp):
        st.last_interrupt_request_ts = 0.0
        st.last_interrupted_idle_ts = 0.0
        _clear_pi_error_probe(st)
    st.session_id = binding.session_id
    st.log_path = lp
    st.known_rollout_paths.add(lp)
    st.log_off = seed.log_offset
    # A bound log is the backend's own transcript surface; from here on its
    # turn rows are observable.
    mark_backend_ready(st, now_ts)
    st.send_latch_log_off = None
    st.send_latch_activity_ts = None
    st.pending_calls = set(seed.pending_calls)
    if seed.pending_calls or seed.idle is False:
        st.busy = True
        st.turn_open = True
        st.turn_has_completion_candidate = False
        if seed.pi_error_pending:
            st.last_pi_error_probe_ts = now_ts
    elif seed.idle is True or latch_only:
        _close_turn_state(st)
    return BrokerLogStateApplyResult(have_sock=have_sock, previous_log_path=prev_lp)


def _detach_current_session_binding(st: "State") -> None:
    for p in (st.log_path, st.last_rollout_path, st.last_detected_rollout_path):
        if p is not None:
            st.ignored_rollout_paths.add(p)
    st.log_path = None
    st.session_id = None
    st.log_off = 0
    st.send_latch_log_off = None
    st.send_latch_activity_ts = None
    st.last_interrupt_request_ts = 0.0
    st.last_interrupted_idle_ts = 0.0
    _clear_pi_error_probe(st)
    st.last_rollout_path = None
    st.last_detected_rollout_path = None
    st.detach_trigger_tail = ""


def _detach_trigger_seen(*, agent_backend: str, tail: str, cleaned: str) -> bool:
    del agent_backend, tail, cleaned
    return False


def _maybe_detach_on_session_switch_trigger(*, st: "State", tail: str, cleaned: str, agent_backend: str) -> bool:
    if not _detach_trigger_seen(agent_backend=agent_backend, tail=tail, cleaned=cleaned):
        return False
    _detach_current_session_binding(st)
    return True
