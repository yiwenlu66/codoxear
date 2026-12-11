from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping

from .agent_backend import get_agent_backend, normalize_agent_backend
from .session_listing import build_public_session_row
from .session_listing import listing_priority
from .session_log_projection import LogDerivedSessionObservation
from .session_log_projection import log_revision as current_log_revision
from .session_model import Session
from .session_store import SessionStore
from .token_signal import TokenObservation
from .token_signal import coerce_token_observation


@dataclass(frozen=True)
class BrokerRuntimeState:
    busy: bool
    queue_len: int
    interrupted_idle: bool = False

    @property
    def allows_interrupted_idle_override(self) -> bool:
        return (not self.busy) and self.queue_len == 0 and self.interrupted_idle


@dataclass(frozen=True)
class HistoryBackfillUpdate:
    updated_ts: float


@dataclass(frozen=True)
class RunSettingsUpdate:
    model_provider: str | None
    preferred_auth_method: str | None
    model: str | None
    reasoning_effort: str | None


@dataclass(frozen=True)
class RuntimeStatus:
    broker: BrokerRuntimeState
    log_exists: bool
    log_idle: bool | None
    send_boundary_unresolved: bool
    busy: bool
    remote_ready: bool


@dataclass(frozen=True)
class SessionRuntimeReadiness:
    status: RuntimeStatus
    local_queue_len: int
    direct_send: bool
    queue_promotion: bool
    unattended_injection: bool


@dataclass(frozen=True)
class ListingRuntimeProbes:
    last_conversation_ts_from_tail: Callable[[Path], float | None]
    read_run_settings_from_log: Callable[[Path, str], tuple[str | None, str | None, str | None]]
    log_size_or_none: Callable[[Path | None], int | None]
    send_boundary_unresolved: Callable[[str, Path | None, int | None], bool]
    idle_from_log_path: Callable[[str, Path], bool]
    current_git_branch: Callable[[Path], str | None]
    commit_log_observation: Callable[[str, LogDerivedSessionObservation], bool] | None = None


@dataclass(frozen=True)
class ListingRuntimeRowsResult:
    rows: list[dict[str, Any]]
    recent_cwd_dirty: bool


def complete_jsonl_offset_before(path: Path, before: int) -> int:
    before = max(0, int(before))
    if before <= 0:
        return 0
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        end = max(0, min(before, size))
        if end <= 0:
            return 0
        f.seek(end - 1)
        if f.read(1) == b"\n":
            return end
        offset = end
        while offset > 0:
            read_size = min(64 * 1024, offset)
            offset -= read_size
            f.seek(offset)
            chunk = f.read(read_size)
            found = chunk.rfind(b"\n")
            if found >= 0:
                return offset + found + 1
    return 0


def last_parseable_json_object_offset_before(path: Path, before: int) -> int:
    before = complete_jsonl_offset_before(path, before)
    if before <= 0:
        return 0

    def prev_newline_before(f: Any, pos: int) -> int:
        search_end = max(0, int(pos))
        while search_end > 0:
            start = max(0, search_end - 64 * 1024)
            f.seek(start)
            chunk = f.read(search_end - start)
            found = chunk.rfind(b"\n")
            if found >= 0:
                return start + found
            search_end = start
        return -1

    with path.open("rb") as f:
        line_end = before
        while line_end > 0:
            prev_nl = prev_newline_before(f, line_end - 1)
            line_start = prev_nl + 1
            f.seek(line_start)
            raw = f.read(line_end - line_start)
            if raw.strip():
                try:
                    obj = json.loads(raw.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    obj = None
                if isinstance(obj, dict):
                    return line_end
            line_end = line_start
    return 0


def log_path_size_or_none(log_path: Path | None) -> int | None:
    if not isinstance(log_path, Path):
        return None
    try:
        return last_parseable_json_object_offset_before(log_path, int(log_path.stat().st_size))
    except OSError:
        return None


def confirmed_send_boundary_unresolved(
    *,
    active: bool,
    last_send_log_path: Path | None,
    last_send_log_size: int | None,
    log_path: Path | None,
    log_size: int | None,
) -> bool:
    if not active:
        return False
    if last_send_log_path is None and last_send_log_size is None:
        return log_path is None or log_size is None or log_size <= 0
    if last_send_log_path != log_path:
        return False
    if last_send_log_size is None:
        return log_size is None or log_size <= 0
    return log_size is None or log_size <= last_send_log_size


def clear_session_confirmed_send_boundary(session: Session) -> None:
    session.last_send_boundary_active = False
    session.last_send_log_path = None
    session.last_send_log_size = None


def session_confirmed_send_boundary_unresolved(session: Session | None, log_path: Path | None, log_size: int | None) -> bool:
    if session is None:
        return False
    return confirmed_send_boundary_unresolved(
        active=bool(session.last_send_boundary_active),
        last_send_log_path=session.last_send_log_path,
        last_send_log_size=session.last_send_log_size,
        log_path=log_path,
        log_size=log_size,
    )


def consume_session_confirmed_send_boundary(session: Session | None, log_path: Path | None, log_size: int | None) -> bool:
    unresolved = session_confirmed_send_boundary_unresolved(session, log_path, log_size)
    if session is not None and session.last_send_boundary_active and not unresolved:
        clear_session_confirmed_send_boundary(session)
    return unresolved


def session_allows_direct_send(session: Session, *, allow_pending_attachment: bool) -> bool:
    if session.commit_unknown_send:
        return False
    if session.pending_attachment and not allow_pending_attachment:
        return False
    return True


def session_allows_queue_promotion(session: Session) -> bool:
    if session.commit_unknown_send:
        return False
    if session.pending_attachment:
        return False
    return True


def reset_session_log_caches(session: Session, *, meta_log_off: int) -> None:
    session.interrupted_idle = False
    session.interrupted_idle_log_off = 0
    session.interrupted_idle_suppressed = False
    session.meta_thinking = 0
    session.meta_thinking_tokens = 0
    session.meta_codex_reasoning_total = None
    session.meta_tools = 0
    session.meta_system = 0
    session.meta_turn_open = False
    session.last_chat_ts = None
    session.last_chat_history_scanned = False
    session.meta_log_off = int(meta_log_off)
    session.delivery_log_off = int(meta_log_off)
    session.idle_cache_log_off = -1
    session.idle_cache_value = None
    session.queue_idle_since = None
    session.queue_sending_item_id = None
    session.model_provider = None
    session.preferred_auth_method = None
    session.model = None
    session.reasoning_effort = None
    session.service_tier = None
    session.run_settings_log_revision = None
    session.log_projection_identity = None
    session.log_projection_revision = None
    session.log_projection_end = 0


def session_transport_from_meta(*, meta: dict[str, Any], clean_optional_text: Callable[[Any], str | None]) -> tuple[str | None, str | None, str | None]:
    transport = clean_optional_text(meta.get("transport"))
    tmux_session = clean_optional_text(meta.get("tmux_session"))
    tmux_window = clean_optional_text(meta.get("tmux_window"))
    if transport is None and (tmux_session is not None or tmux_window is not None):
        transport = "tmux"
    return transport, tmux_session, tmux_window


def _pid_alive(pid: Any) -> bool:
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False
    try:
        os.kill(pid_int, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False
    return True

def session_run_settings_from_meta(
    *,
    meta: dict[str, Any],
    log_path: Path | None,
    agent_backend: str,
    clean_optional_text: Callable[[Any], str | None],
    normalize_requested_preferred_auth_method: Callable[[Any], str | None],
    display_reasoning_effort: Callable[[Any], str | None],
    display_pi_reasoning_effort: Callable[[Any], str | None],
    normalize_requested_cc_reasoning_effort: Callable[[Any], str | None],
    read_run_settings_from_log: Callable[..., tuple[str | None, str | None, str | None]],
) -> tuple[str | None, str | None, str | None, str | None]:
    backend_name = normalize_agent_backend(agent_backend)
    model_provider = clean_optional_text(meta.get("model_provider"))
    preferred_auth_method = normalize_requested_preferred_auth_method(meta.get("preferred_auth_method"))
    model = clean_optional_text(meta.get("model"))
    effort_normalizers = {
        "codex": display_reasoning_effort,
        "pi": display_pi_reasoning_effort,
        "cc": normalize_requested_cc_reasoning_effort,
        "none": lambda _value: None,
        "native": clean_optional_text,
    }
    normalize_effort = effort_normalizers[get_agent_backend(backend_name).capabilities.reasoning_effort_format]
    reasoning_effort = normalize_effort(meta.get("reasoning_effort"))
    # Live bridge-sourced settings win over the log replay: the terminal's
    # latest model/thinking change may not be in the log yet (a native-selector
    # change is logged at the next turn, not immediately), so a live session's
    # self-reported value is authoritative over a stale log record.
    live = meta.get("live_run_settings")
    live_effort = None
    live_model = None
    live_provider = None
    if isinstance(live, dict):
        live_provider = live.get("model_provider") if isinstance(live.get("model_provider"), str) else None
        live_model = live.get("model") if isinstance(live.get("model"), str) else None
        raw_live_effort = live.get("reasoning_effort")
        live_effort = normalize_effort(raw_live_effort)
    # A live sidecar value is direct evidence from the currently-running
    # backend and therefore wins over launch intent and delayed JSONL replay.
    # This includes CC: its effort is observed from a post-launch
    # ``settings.json`` revision because CC JSONL deliberately has no effort
    # field to replay.
    if live_provider:
        model_provider = live_provider
    if live_model:
        model = live_model
    if live_effort:
        reasoning_effort = live_effort
    # A live broker maintains the sidecar's live_run_settings from the bridge
    # caps on every lifecycle event, so for a running session those values are
    # current — and they beat the log replay, which lags a terminal change (a
    # native-selector change is logged at the next turn, not immediately).
    # The log's model_change events are the fallback authority for model and
    # provider: they cover dead sessions and sessions whose bridge predates
    # live model reporting. Effort: bridge live value wins (it reports the
    # current thinking level).
    # When the live bridge values cover provider, model, and effort, the log
    # replay below would be discarded by every `not live_*` guard, so skip the
    # read entirely: a live session's growing log would otherwise be replayed
    # in full on every poll.
    if live_provider and live_model and live_effort:
        return model_provider, preferred_auth_method, model, reasoning_effort
    if log_path is not None and log_path.exists():
        log_provider, log_model, log_effort = read_run_settings_from_log(log_path, agent_backend=backend_name)
        if log_provider is not None and not live_provider:
            model_provider = log_provider
        if log_model is not None and not live_model:
            model = log_model
        if log_effort is not None and not live_effort:
            reasoning_effort = log_effort
    return model_provider, preferred_auth_method, model, reasoning_effort


def apply_history_backfill(
    session: Session | None,
    *,
    expected_log_path: Path,
    conversation_ts: float | None,
) -> HistoryBackfillUpdate | None:
    if session is None or session.log_path != expected_log_path or session.last_chat_history_scanned:
        return None
    session.last_chat_history_scanned = True
    if isinstance(conversation_ts, (int, float)):
        session.last_chat_ts = float(conversation_ts)
    updated_ts = float(session.last_chat_ts) if isinstance(session.last_chat_ts, (int, float)) else float(session.start_ts)
    return HistoryBackfillUpdate(updated_ts=updated_ts)


def apply_run_settings_backfill(
    session: Session | None,
    *,
    expected_log_path: Path,
    log_provider: str | None,
    log_model: str | None,
    log_effort: str | None,
    log_revision: tuple[int, int, int, int] | None = None,
) -> RunSettingsUpdate | None:
    if session is None or session.log_path != expected_log_path:
        return None
    # Pi's model_change event is authoritative even while the bridge is live:
    # the bridge owns interactive thinking control, but Pi's native /model
    # command records its effective provider/model only in the session log.
    # Applying that evidence here keeps the sidebar current without inventing
    # a second browser-side model cache. A bridge-provided thinking level can
    # precede its log record, so retain that bridge authority for effort.
    bridge_live = bool(getattr(session, "pi_thinking_command", False)) and _pid_alive(getattr(session, "broker_pid", None))
    if log_provider is not None:
        session.model_provider = log_provider
    if log_model is not None:
        session.model = log_model
    if log_effort is not None and not bridge_live:
        session.reasoning_effort = log_effort
    if log_revision is not None:
        session.run_settings_log_revision = log_revision
    return RunSettingsUpdate(
        model_provider=session.model_provider,
        preferred_auth_method=session.preferred_auth_method,
        model=session.model,
        reasoning_effort=session.reasoning_effort,
    )


def _commit_listing_observation(
    probes: ListingRuntimeProbes,
    sessions: MutableMapping[str, Session],
    lock: Any,
    session_id: str,
    observation: LogDerivedSessionObservation,
) -> bool:
    if probes.commit_log_observation is not None:
        return bool(probes.commit_log_observation(session_id, observation))
    # Direct-call test/embedding compatibility: production injects the ordered
    # coordinator owner. This fallback preserves the focused function seam and
    # is unreachable from SessionManager's production wiring.
    with lock:
        session = sessions.get(session_id)
        if session is None or session.log_path != observation.log_path:
            return False
        if observation.last_conversation_ts is not None:
            session.last_chat_ts = observation.last_conversation_ts
        if observation.history_scanned:
            session.last_chat_history_scanned = True
        if observation.model_provider is not None:
            session.model_provider = observation.model_provider
        if observation.model is not None:
            session.model = observation.model
        bridge_live = bool(session.pi_thinking_command) and _pid_alive(session.broker_pid)
        if observation.reasoning_effort is not None and not bridge_live:
            session.reasoning_effort = observation.reasoning_effort
        if observation.settings_revision is not None:
            session.run_settings_log_revision = observation.settings_revision
        return True


def build_runtime_enriched_session_rows(
    *,
    staged_rows: list[dict[str, Any]],
    sessions: MutableMapping[str, Session],
    lock: Any,
    store: SessionStore,
    probes: ListingRuntimeProbes,
    now_ts: float,
    provider_choice_for_settings: Callable[[str | None, str | None], str],
    priority_half_life_seconds: float,
    priority_bucket_seconds: float,
) -> ListingRuntimeRowsResult:
    recent_cwd_dirty = False
    out: list[dict[str, Any]] = []
    for it in staged_rows:
        sid = str(it["session_id"])
        log_exists = bool(it.get("log_exists"))
        log_path_obj = it.get("_log_path_obj")
        if bool(it.get("needs_history_scan")) and isinstance(log_path_obj, Path):
            try:
                conv_ts = probes.last_conversation_ts_from_tail(log_path_obj)
            except FileNotFoundError:
                conv_ts = None
            revision = current_log_revision(log_path_obj)
            committed = bool(
                revision is not None
                and _commit_listing_observation(
                    probes,
                    sessions,
                    lock,
                    sid,
                    LogDerivedSessionObservation(
                        log_path=log_path_obj,
                        revision=revision,
                        start_off=0,
                        end_off=revision[2],
                        last_conversation_ts=conv_ts,
                        history_scanned=True,
                    ),
                )
            )
            with lock:
                s_cur = sessions.get(sid)
                if committed and s_cur is not None:
                    updated_ts = float(s_cur.last_chat_ts) if isinstance(s_cur.last_chat_ts, (int, float)) else float(s_cur.start_ts)
                    it["updated_ts"] = updated_ts
                    recent_cwd_dirty = recent_cwd_dirty or store.note_recent_cwd(s_cur.cwd, updated_ts)
                    priority = listing_priority(
                        now_ts=now_ts,
                        updated_ts=updated_ts,
                        priority_offset=float(it.get("priority_offset", 0.0)),
                        blocked=bool(it.get("blocked")),
                        snoozed=bool(it.get("snoozed")),
                        half_life_seconds=priority_half_life_seconds,
                        bucket_seconds=priority_bucket_seconds,
                    )
                    it["time_priority"] = priority.time_priority
                    it["base_priority"] = priority.base_priority
                    it["final_priority"] = priority.final_priority
        if bool(it.get("needs_run_settings")) and isinstance(log_path_obj, Path):
            log_revision = it.get("run_settings_log_revision")
            if not (
                isinstance(log_revision, tuple)
                and len(log_revision) == 4
                and all(isinstance(value, int) for value in log_revision)
            ):
                log_revision = None
            try:
                log_provider, log_model, log_effort = probes.read_run_settings_from_log(
                    log_path_obj,
                    str(it.get("agent_backend") or "codex"),
                )
            except (FileNotFoundError, ValueError):
                log_provider = log_model = log_effort = None
            committed = bool(
                log_revision is not None
                and _commit_listing_observation(
                    probes,
                    sessions,
                    lock,
                    sid,
                    LogDerivedSessionObservation(
                        log_path=log_path_obj,
                        revision=log_revision,
                        start_off=0,
                        end_off=log_revision[2],
                        model_provider=log_provider,
                        model=log_model,
                        reasoning_effort=log_effort,
                        settings_revision=log_revision,
                    ),
                )
            )
            with lock:
                s_cur = sessions.get(sid)
                # A rejected observation means a newer concurrent commit or a
                # rebind won while the full-log read ran outside the lock. The
                # response must still project the registry's current authority,
                # rather than returning the stale row staged before that work.
                if s_cur is not None:
                    it["model_provider"] = s_cur.model_provider
                    it["preferred_auth_method"] = s_cur.preferred_auth_method
                    it["model"] = s_cur.model
                    it["reasoning_effort"] = s_cur.reasoning_effort
                    it["provider_choice"] = provider_choice_for_settings(
                        s_cur.model_provider,
                        s_cur.preferred_auth_method,
                    )
        log_path_for_boundary = log_path_obj if isinstance(log_path_obj, Path) else None
        log_size = probes.log_size_or_none(log_path_for_boundary)
        boundary_unresolved = probes.send_boundary_unresolved(sid, log_path_for_boundary, log_size)
        broker_runtime = broker_runtime_state(
            {
                "busy": bool(it.get("state_busy")),
                "queue_len": int(it.get("broker_queue_len", 0)),
                "interrupted_idle": bool(it.get("interrupted_idle")),
            }
        )
        if bool(it.get("lost")):
            busy_out = False
        elif get_agent_backend(str(it.get("agent_backend") or "codex")).capabilities.busy_authority == "control":
            busy_out = broker_runtime.busy
        else:
            try:
                log_idle = (
                    bool(probes.idle_from_log_path(sid, log_path_obj))
                    if log_exists and isinstance(log_path_obj, Path) and not boundary_unresolved
                    else None
                )
                busy_out = resolve_runtime_status(
                    broker=broker_runtime,
                    log_exists=log_exists and isinstance(log_path_obj, Path),
                    log_idle=log_idle,
                    send_boundary_unresolved=boundary_unresolved,
                ).busy
            except FileNotFoundError:
                busy_out = False
        cwd_path_obj = it.get("_cwd_path_obj")
        git_branch = probes.current_git_branch(cwd_path_obj) if isinstance(cwd_path_obj, Path) else None
        out.append(build_public_session_row(it, git_branch=git_branch, busy=bool(busy_out)))
    return ListingRuntimeRowsResult(rows=out, recent_cwd_dirty=recent_cwd_dirty)


def broker_runtime_state(state: Mapping[str, Any]) -> BrokerRuntimeState:
    if not isinstance(state, Mapping) or "busy" not in state or "queue_len" not in state:
        raise ValueError("invalid broker state response")
    busy_raw = state.get("busy")
    queue_len_raw = state.get("queue_len")
    if not isinstance(busy_raw, bool):
        raise ValueError("invalid broker state response")
    if isinstance(queue_len_raw, bool) or not isinstance(queue_len_raw, int) or queue_len_raw < 0:
        raise ValueError("invalid broker state response")
    interrupted_idle_raw = state.get("interrupted_idle", False)
    if not isinstance(interrupted_idle_raw, bool):
        raise ValueError("invalid broker state response")
    return BrokerRuntimeState(busy=busy_raw, queue_len=int(queue_len_raw), interrupted_idle=interrupted_idle_raw)


_SEND_VERDICTS = frozenset({"undelivered", "unconfirmed"})
# The server's own copy of the proof vocabulary: it is the second gate on a
# claim that can move the user's text, and it must reject an unproven one even
# when the broker that sent it is older (or buggier) than this release.
_DELIVERY_PROOF_REASONS = frozenset({"ui_prompt", "editor_holds_text"})


def broker_send_verdict(state: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate the broker's delivery claim about one submission.

    ``undelivered`` is positive proof the prompt never reached the backend's
    agent loop; ``unconfirmed`` only means the broker saw no delivery evidence
    within its quiet window. The browser may retract the optimistic echo and
    restore the draft for the first; for the second it must keep the prompt
    where the user can see it, because the backend may simply still be in
    preflight.

    Two skew rules make this safe across a deploy, where the server restarts but
    live brokers keep running the previous release:

    * a schema-1 broker's ``undelivered`` carries no proof reason, so it is
      downgraded to ``unconfirmed`` (never to a retraction);
    * an unrecognized verdict value is a protocol extension, not corruption, so
      it is ignored rather than raised — no claim reaches the UI either way.
    """
    if not isinstance(state, Mapping):
        raise ValueError("invalid broker send verdict")
    if "send_verdict" not in state or state.get("send_verdict") is None:
        return None
    value = state.get("send_verdict")
    if not isinstance(value, dict):
        raise ValueError("invalid broker send verdict")
    send_id = value.get("send_id")
    verdict = value.get("verdict")
    reason = value.get("reason")
    ts = value.get("ts")
    if (
        not isinstance(send_id, str)
        or not 1 <= len(send_id) <= 120
        or not isinstance(verdict, str)
        or isinstance(ts, bool)
        or not isinstance(ts, (int, float))
        or not math.isfinite(float(ts))
        or ts < 0
    ):
        raise ValueError("invalid broker send verdict")
    if reason is not None and (not isinstance(reason, str) or not 1 <= len(reason) <= 64):
        raise ValueError("invalid broker send verdict")
    if verdict not in _SEND_VERDICTS:
        return None
    if verdict == "undelivered" and reason not in _DELIVERY_PROOF_REASONS:
        verdict = "unconfirmed"
    return {"send_id": send_id, "verdict": verdict, "reason": reason or "silence", "ts": float(ts)}


def broker_runtime_state_with_session_idle_authority(
    state: Mapping[str, Any],
    *,
    session_interrupted_idle: bool,
) -> BrokerRuntimeState:
    """Build the readiness BrokerRuntimeState, splitting authority at the
    interrupted-idle boundary.

    The raw broker response is authoritative for ``busy`` and ``queue_len``:
    both fields are validated exactly as the broker sent them (a malformed
    response still raises, and the raw ``interrupted_idle`` is type-validated
    too so a corrupt broker reply fails loud). The stored, suppression-aware
    ``Session.interrupted_idle`` flag is authoritative for the interrupted-idle
    override, because the listing / log watcher may have suppressed a stale
    broker ``interrupted_idle:true`` (``Session.interrupted_idle`` is already
    False in that case). Reading the override from the raw broker value would
    let that stale value reactivate send / queue / attachment / unattended
    readiness while the sidebar projects busy.

    Every readiness consumer that drives direct send, queue promotion,
    attachment injection, or unattended injection must build its
    BrokerRuntimeState through this helper rather than raw
    ``broker_runtime_state``.
    """
    raw = broker_runtime_state(state)
    return BrokerRuntimeState(
        busy=raw.busy,
        queue_len=raw.queue_len,
        interrupted_idle=bool(session_interrupted_idle),
    )


def broker_busy_queue(state: Mapping[str, Any]) -> tuple[bool, int]:
    broker = broker_runtime_state(state)
    return broker.busy, broker.queue_len


def broker_interrupted_idle(state: Mapping[str, Any]) -> bool:
    return broker_runtime_state(state).interrupted_idle


def broker_allows_interrupted_idle_override(state: Mapping[str, Any]) -> bool:
    return broker_runtime_state(state).allows_interrupted_idle_override


def set_session_send_verdict(session: Session, value: dict[str, Any] | None) -> None:
    session.send_verdict = dict(value) if value is not None else None


def set_session_interrupted_idle(session: Session, value: bool) -> None:
    """Set ``interrupted_idle`` and maintain its log-offset baseline.

    When ``interrupted_idle`` first becomes True the current rollout-log size is
    recorded so the log watcher can tell post-interrupt activity (which
    invalidates the override) from the interrupted turn's own non-final tail
    (which must keep the override alive). Repeated broker polls that report the
    same interrupted-idle state must not move an existing baseline forward: the
    listing path polls broker state before reading log deltas, so re-baselining
    would hide exactly the post-interrupt activity the watcher needs to clear.
    Clearing the flag resets the baseline and any stale-true suppression so a
    later interrupt can record a fresh offset.
    """
    if not value:
        session.interrupted_idle = False
        session.interrupted_idle_log_off = 0
        session.interrupted_idle_suppressed = False
        return
    if session.interrupted_idle_suppressed:
        session.interrupted_idle = False
        session.interrupted_idle_log_off = 0
        return
    if session.interrupted_idle and int(session.interrupted_idle_log_off) > 0:
        return
    session.interrupted_idle = True
    log_path = session.log_path
    if log_path is None:
        session.interrupted_idle_log_off = 0
        return
    try:
        session.interrupted_idle_log_off = int(log_path.stat().st_size)
    except OSError:
        session.interrupted_idle_log_off = 0


def suppress_session_interrupted_idle(session: Session) -> None:
    """Clear a proven-stale interrupted-idle override.

    This differs from a broker ``false`` update: the broker may keep returning
    the old ``true`` value. Suppression prevents that stale value from
    reactivating the override until the broker reports false or the session/log
    is reset.
    """
    session.interrupted_idle = False
    session.interrupted_idle_log_off = 0
    session.interrupted_idle_suppressed = True


def resolve_runtime_status(
    *,
    broker: BrokerRuntimeState,
    log_exists: bool,
    log_idle: bool | None,
    send_boundary_unresolved: bool,
) -> RuntimeStatus:
    log_bound = bool(log_exists)
    boundary = bool(send_boundary_unresolved)
    if broker.queue_len > 0:
        return RuntimeStatus(
            broker=broker,
            log_exists=log_bound,
            log_idle=None,
            send_boundary_unresolved=boundary,
            busy=True,
            remote_ready=False,
        )
    if log_bound and (not boundary) and not isinstance(log_idle, bool):
        raise ValueError("log_idle is required for a bound transcript log")
    if boundary:
        busy = True
    elif not log_bound:
        busy = False
    else:
        busy = not (bool(log_idle) or broker.allows_interrupted_idle_override)

    # A real turn requires a bound transcript log. Pre-log broker busy (e.g. the
    # Codex TUI "esc to interrupt" startup hint recorded by the turn-state
    # reducer before any rollout log exists) is startup noise, not a real turn:
    # it must not gate first input, and there is no log-watcher idle path to ever
    # clear it. Broker busy therefore gates readiness only once a log is bound
    # (handled by the log_idle branch above); the unresolved-send-boundary path
    # still fails loud for a genuinely broken first send.
    if boundary:
        remote_ready = False
    elif log_bound and (log_idle is not True) and not broker.allows_interrupted_idle_override:
        remote_ready = False
    else:
        remote_ready = True

    return RuntimeStatus(
        broker=broker,
        log_exists=log_bound,
        log_idle=log_idle if log_bound else None,
        send_boundary_unresolved=boundary,
        busy=busy,
        remote_ready=remote_ready,
    )


def session_runtime_readiness(
    status: RuntimeStatus,
    *,
    local_queue_len: int = 0,
    direct_send_precondition: bool = True,
    queue_promotion_precondition: bool = True,
) -> SessionRuntimeReadiness:
    queue_len = max(0, int(local_queue_len))
    direct_send = bool(status.remote_ready and direct_send_precondition)
    queue_promotion = bool(status.remote_ready and queue_promotion_precondition)
    unattended_injection = bool(status.remote_ready and queue_len == 0)
    return SessionRuntimeReadiness(
        status=status,
        local_queue_len=queue_len,
        direct_send=direct_send,
        queue_promotion=queue_promotion,
        unattended_injection=unattended_injection,
    )


def select_runtime_token(
    *,
    broker_state: Mapping[str, Any],
    session_token: dict[str, Any] | None,
    token_update: TokenObservation | dict[str, Any] | None,
    log_available: bool,
) -> dict[str, Any] | None:
    if "token" in broker_state:
        broker_token = broker_state.get("token")
        if not (isinstance(broker_token, dict) or broker_token is None):
            raise ValueError("invalid token from broker state response")
    token_observation = coerce_token_observation(token_update)
    if token_observation.observed:
        return token_observation.public_token
    if isinstance(session_token, dict):
        return session_token
    if (not log_available) and "token" in broker_state and isinstance(broker_state.get("token"), dict):
        return broker_state.get("token")
    return None
