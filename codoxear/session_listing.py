from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .agent_backend import get_agent_backend
from .session_cleaners import clean_priority_offset, sidebar_snoozed
from .session_display import sidebar_display_name
from .session_model import Session
from .session_store import SessionStore
from .session_store import public_staged_attachments
from .slash_commands import slash_commands_for_backend
from .unattended import unattended_config_key
from .util import _codex_sessions_dir_for_log
from .util import scan_active_cc_subagents
from .util import scan_active_codex_subagents
from .util import scan_active_pi_subagents


@dataclass(frozen=True)
class ListingPriority:
    time_priority: float
    base_priority: float
    final_priority: float


@dataclass(frozen=True)
class ActiveSessionSnapshot:
    rows: list[dict[str, Any]]
    files_dirty: bool
    sidebar_dirty: bool
    recent_cwd_dirty: bool


@dataclass(frozen=True)
class ActiveSessionRowFacts:
    session_id: str
    thread_id: str
    pid: int
    broker_pid: int
    agent_backend: str
    owned: bool
    transport: str | None
    cwd: str
    start_ts: float
    updated_ts: float
    log_path: Path | None
    log_exists: bool
    needs_run_settings: bool
    needs_history_scan: bool
    state_busy: bool
    interrupted_idle: bool
    broker_queue_len: int
    last_send_boundary_active: bool
    last_send_log_path: Path | None
    last_send_log_size: int | None
    queue_len: int
    queue_recovery: bool
    pending_attachment: bool
    staged_attachments: list[dict[str, Any]]
    commit_unknown_send: Mapping[str, Any] | None
    send_verdict: dict[str, Any] | None
    token: Any
    thinking: int
    thinking_tokens: int
    tools: int
    system: int
    unattended_enabled: bool
    unattended_request: str
    unattended_cooldown_minutes: int
    unattended_remaining_injections: int
    alias: str
    draft_updated_ts: float
    files: list[Any]
    cwd_path: Path | None
    model_provider: str | None
    preferred_auth_method: str | None
    provider_choice: str
    model: str | None
    reasoning_effort: str | None
    service_tier: str | None
    tmux_session: str | None
    tmux_window: str | None
    launch_id: str | None
    spawn_nonce: str | None
    priority_offset: float
    snooze_until: float | None
    dependency_session_id: str | None
    time_priority: float
    base_priority: float
    final_priority: float
    blocked: bool
    snoozed: bool
    oar_runtime: str | None = None
    runtime_error: str | None = None
    review_comments_rev: float = 0.0
    snoozed_indefinitely: bool = False
    lost: bool = False
    pi_thinking_command: bool = False
    # Live session-title control, and the backend's own recorded title. The
    # display name stays `alias`; these are diagnostics plus the adoption source.
    session_name_control: bool = False
    backend_session_name: str = ""
    slash_commands: list[dict[str, str]] = field(default_factory=list)
    subagents_running: int = 0
    subagent_details: list[dict[str, Any]] = field(default_factory=list)
    attachments_revision: int = 0
    # Completed-reply unread count published by the manager's unread registry.
    unread_count: int = 0
    run_settings_log_revision: tuple[int, int, int, int] | None = None


def clip01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return float(value)


def priority_from_elapsed_seconds(elapsed_s: float, *, half_life_seconds: float) -> float:
    if elapsed_s <= 0:
        return 1.0
    return clip01(math.exp(-(math.log(2.0) / float(half_life_seconds)) * float(elapsed_s)))


def sidebar_priority_elapsed_seconds(elapsed_s: float, *, bucket_seconds: float) -> float:
    elapsed = max(0.0, float(elapsed_s))
    bucket = float(bucket_seconds)
    if bucket <= 0:
        return elapsed
    return math.floor(elapsed / bucket) * bucket


def sidebar_time_priority_from_elapsed_seconds(elapsed_s: float, *, half_life_seconds: float, bucket_seconds: float) -> float:
    return priority_from_elapsed_seconds(
        sidebar_priority_elapsed_seconds(elapsed_s, bucket_seconds=bucket_seconds),
        half_life_seconds=half_life_seconds,
    )


def listing_priority(
    *,
    now_ts: float,
    updated_ts: float,
    priority_offset: float,
    blocked: bool,
    snoozed: bool,
    half_life_seconds: float,
    bucket_seconds: float,
) -> ListingPriority:
    elapsed_s = max(0.0, now_ts - updated_ts)
    time_priority = sidebar_time_priority_from_elapsed_seconds(
        elapsed_s,
        half_life_seconds=half_life_seconds,
        bucket_seconds=bucket_seconds,
    )
    base_priority = clip01(time_priority + priority_offset)
    final_priority = 0.0 if (snoozed or blocked) else base_priority
    return ListingPriority(time_priority=time_priority, base_priority=base_priority, final_priority=final_priority)


def reorder_target_offset(
    *, time_priority: float, above_priority: float | None, below_priority: float | None,
) -> tuple[float, bool]:
    """Compute one row's offset; report bounds that prevent its target score."""
    if above_priority is None and below_priority is None:
        raise ValueError("above or below required")
    if above_priority is not None and below_priority is not None:
        target = (above_priority + below_priority) / 2
    elif below_priority is not None:
        target = below_priority + 0.005
    else:
        target = above_priority - 0.005
    rounded = round(target - time_priority, 4)
    offset = clean_priority_offset(max(-1.0, min(1.0, rounded)))
    # A clipped score of 1 cannot outrank a neighbour already at 1: the
    # unchanged recency tiebreak, rather than this offset, decides their order.
    saturated_tie = clip01(time_priority + offset) == 1.0 and (
        above_priority == 1.0 or below_priority == 1.0
    )
    return offset, offset == rounded and not saturated_tie


def _queue_has_recovery_item(queue: Sequence[Any]) -> bool:
    return any(isinstance(item, dict) and (bool(item.get("commit_unknown")) or bool(item.get("orphan_recovery"))) for item in queue)


def _float_from_number(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _redact_generated_attachment_prefix_paths(text: str) -> str:
    lines = text.splitlines()
    if not lines:
        return text
    redacted: list[str] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        prefix, sep, path = line.partition(": ")
        if not sep or not prefix.startswith("Attachment ") or not prefix[len("Attachment ") :].isdigit() or not path.startswith("/"):
            break
        redacted.append(f"{prefix}: <path redacted>")
        idx += 1
    if idx == 0:
        return text
    redacted.extend(lines[idx:])
    return "\n".join(redacted)


def _commit_unknown_text(record: Mapping[str, Any] | None) -> str | None:
    if not isinstance(record, Mapping):
        return None
    display_text = record.get("display_text")
    if isinstance(display_text, str) and display_text.strip():
        return display_text
    text = record.get("text")
    return _redact_generated_attachment_prefix_paths(text) if isinstance(text, str) else None


def _commit_unknown_created_ts(record: Mapping[str, Any] | None) -> float | None:
    if not isinstance(record, Mapping):
        return None
    return _float_from_number(record.get("created_ts"))


def _orphan_recovery_ts(direct_record: Mapping[str, Any], queue: Sequence[Any], *, now_ts: float) -> float:
    ts_candidates: list[float] = []
    direct_created_ts = _float_from_number(direct_record.get("created_ts"))
    if direct_created_ts is not None:
        ts_candidates.append(direct_created_ts)
    for item in queue:
        if not isinstance(item, dict):
            continue
        commit_unknown_ts = _float_from_number(item.get("commit_unknown_ts"))
        created_ts = _float_from_number(item.get("created_ts"))
        if commit_unknown_ts is not None:
            ts_candidates.append(commit_unknown_ts)
        elif created_ts is not None:
            ts_candidates.append(created_ts)
    return max([t for t in ts_candidates if math.isfinite(t) and t > 0], default=now_ts)


_PRIVATE_LISTING_KEYS = (
    "_log_path_obj",
    "_cwd_path_obj",
    "log_exists",
    "run_settings_log_revision",
    "needs_run_settings",
    "needs_history_scan",
    "state_busy",
    "interrupted_idle",
    "broker_queue_len",
    "last_send_boundary_active",
    "last_send_log_path",
    "last_send_log_size",
)


def _public_subagent_details(runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Project compact, safe-to-render details from backend scanner records."""
    details: list[dict[str, Any]] = []
    for run in runs:
        source = run.get("detail")
        source = source if isinstance(source, Mapping) else {}
        role = source.get("role")
        model = source.get("model")
        tools = source.get("tools")
        tokens = source.get("tokens")
        details.append({
            "role": role.strip()[:160] if isinstance(role, str) and role.strip() else None,
            "model": model.strip()[:200] if isinstance(model, str) and model.strip() else None,
            "tools": int(tools) if isinstance(tools, (int, float)) and not isinstance(tools, bool) and tools >= 0 else None,
            "tokens": int(tokens) if isinstance(tokens, (int, float)) and not isinstance(tokens, bool) and tokens >= 0 else None,
        })
    return details


def build_active_session_row(facts: ActiveSessionRowFacts) -> dict[str, Any]:
    commit_unknown = facts.commit_unknown_send if isinstance(facts.commit_unknown_send, Mapping) else None
    return {
        "session_id": facts.session_id,
        "thread_id": facts.thread_id,
        "pid": facts.pid,
        "broker_pid": facts.broker_pid,
        "agent_backend": facts.agent_backend,
        **({"oar_runtime": facts.oar_runtime} if facts.oar_runtime else {}),
        "pi_thinking_command": bool(get_agent_backend(facts.agent_backend).capabilities.settings_control == "pi_bridge" and facts.pi_thinking_command),
        "session_name_control": bool(facts.session_name_control),
        "backend_session_name": facts.backend_session_name,
        "slash_commands": slash_commands_for_backend(facts.agent_backend, facts.slash_commands, pi_bridge_capable=bool(facts.pi_thinking_command)),
        "owned": facts.owned,
        "transport": facts.transport,
        "cwd": facts.cwd,
        "start_ts": facts.start_ts,
        "updated_ts": facts.updated_ts,
        "log_path": (str(facts.log_path) if facts.log_path is not None else None),
        "_log_path_obj": facts.log_path,
        "log_exists": facts.log_exists,
        "run_settings_log_revision": facts.run_settings_log_revision,
        "needs_run_settings": facts.needs_run_settings,
        "needs_history_scan": facts.needs_history_scan,
        "state_busy": facts.state_busy,
        "interrupted_idle": facts.interrupted_idle,
        "broker_queue_len": facts.broker_queue_len,
        "last_send_boundary_active": facts.last_send_boundary_active,
        "last_send_log_path": facts.last_send_log_path,
        "last_send_log_size": facts.last_send_log_size,
        "queue_len": facts.queue_len,
        "queue_recovery": facts.queue_recovery,
        "pending_attachment": facts.pending_attachment,
        "attachments_revision": facts.attachments_revision,
        "staged_attachments": public_staged_attachments(facts.staged_attachments),
        "commit_unknown_send": bool(commit_unknown),
        "commit_unknown_send_text": _commit_unknown_text(commit_unknown),
        "commit_unknown_send_ts": _commit_unknown_created_ts(commit_unknown),
        "send_verdict": facts.send_verdict,
        **({"error": facts.runtime_error} if facts.runtime_error else {}),
        "token": facts.token,
        "thinking": facts.thinking,
        "thinking_tokens": facts.thinking_tokens,
        "tools": facts.tools,
        "system": facts.system,
        "unattended_enabled": facts.unattended_enabled,
        "unattended_request": facts.unattended_request,
        "unattended_cooldown_minutes": facts.unattended_cooldown_minutes,
        "unattended_remaining_injections": facts.unattended_remaining_injections,
        "alias": facts.alias,
        "display_name": sidebar_display_name({"alias": facts.alias, "cwd": facts.cwd}),
        "draft_updated_ts": float(facts.draft_updated_ts),
        "review_comments_rev": float(facts.review_comments_rev),
        "files": list(facts.files),
        "_cwd_path_obj": facts.cwd_path,
        "model_provider": facts.model_provider,
        "preferred_auth_method": facts.preferred_auth_method,
        "provider_choice": facts.provider_choice,
        "model": facts.model,
        "reasoning_effort": facts.reasoning_effort,
        "service_tier": facts.service_tier,
        "tmux_session": facts.tmux_session,
        "tmux_window": facts.tmux_window,
        "launch_id": facts.launch_id,
        "spawn_nonce": facts.spawn_nonce,
        "priority_offset": facts.priority_offset,
        "snooze_until": facts.snooze_until,
        "snoozed_indefinitely": facts.snoozed_indefinitely,
        "dependency_session_id": facts.dependency_session_id,
        "time_priority": facts.time_priority,
        "base_priority": facts.base_priority,
        "final_priority": facts.final_priority,
        "blocked": facts.blocked,
        "snoozed": facts.snoozed,
        "lost": bool(facts.lost),
        "unread_count": max(0, int(facts.unread_count)),
        "subagents_running": max(0, int(facts.subagents_running)),
        "subagent_details": _public_subagent_details(facts.subagent_details),
    }


def _log_revision(log_path: Path | None) -> tuple[int, int, int, int] | None:
    if log_path is None:
        return None
    try:
        stat = log_path.stat()
    except FileNotFoundError:
        return None
    return (int(stat.st_dev), int(stat.st_ino), int(stat.st_size), int(stat.st_mtime_ns))


def build_active_session_rows_snapshot(
    *,
    sessions: Iterable[Session],
    queues: Mapping[str, Any] | None,
    unattended: Mapping[str, Any],
    aliases: Mapping[str, Any],
    store: SessionStore,
    now_ts: float,
    unattended_default_idle_minutes: int,
    unattended_default_max_injections: int,
    clean_unattended_cooldown_minutes: Callable[[Any], int],
    clean_unattended_remaining_injections: Callable[..., int],
    provider_choice_for_settings: Callable[..., str],
    resolve_session_cwd: Callable[[str], Path],
    priority_half_life_seconds: float,
    priority_bucket_seconds: float,
    subagent_runs: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> ActiveSessionSnapshot:
    session_list = list(sessions)
    active_ids = {s.session_id for s in session_list}
    files_dirty = False
    sidebar_dirty = False
    recent_cwd_dirty = False
    rows: list[dict[str, Any]] = []
    active_subagent_runs = dict(scan_active_pi_subagents()) if subagent_runs is None else subagent_runs
    if subagent_runs is None:
        codex_sessions_dirs = {
            sessions_dir
            for s in session_list
            if get_agent_backend(s.agent_backend).capabilities.subagent_source == "codex" and s.log_path is not None
            for sessions_dir in (_codex_sessions_dir_for_log(s.log_path),)
            if sessions_dir is not None
        }
        for parent_thread_id, runs in scan_active_codex_subagents(sessions_dirs=codex_sessions_dirs).items():
            active_subagent_runs[parent_thread_id] = runs
        cc_parent_broker_pids = {
            s.thread_id: s.broker_pid
            for s in session_list
            if get_agent_backend(s.agent_backend).capabilities.subagent_source == "cc" and s.owned and s.thread_id and s.broker_pid > 0
        }
        for parent_session_id, runs in scan_active_cc_subagents(parent_broker_pids=cc_parent_broker_pids).items():
            active_subagent_runs[parent_session_id] = runs
    for s in session_list:
        config_key = unattended_config_key(s)
        scoped_cfg = unattended.get(config_key)
        legacy_cfg = unattended.get(s.session_id)
        cfg0 = scoped_cfg if isinstance(scoped_cfg, dict) else legacy_cfg
        unattended_cooldown_minutes = (
            clean_unattended_cooldown_minutes(cfg0.get("cooldown_minutes")) if isinstance(cfg0, dict) else unattended_default_idle_minutes
        )
        unattended_remaining_injections = (
            clean_unattended_remaining_injections(cfg0.get("remaining_injections"), allow_zero=True)
            if isinstance(cfg0, dict)
            else unattended_default_max_injections
        )
        unattended_enabled = bool(cfg0.get("enabled")) and unattended_remaining_injections > 0 if isinstance(cfg0, dict) else False
        unattended_request = cfg0.get("request") if isinstance(cfg0, dict) and isinstance(cfg0.get("request"), str) else ""
        alias = aliases.get(s.session_id)
        if not isinstance(alias, str):
            alias = ""
        draft_updated_ts = store.draft_store.updated_ts(store.drafts, s.session_id)
        files, file_history_dirty = store.file_history_for_keys(f"sid:{s.session_id}", [s.session_id])
        files_dirty = files_dirty or file_history_dirty
        log_revision = _log_revision(s.log_path)
        log_exists = log_revision is not None
        # Log settings are log-authoritative after a dead/reconnected broker,
        # but an unchanged file cannot produce a new setting.  Avoid replaying
        # its (potentially multi-megabyte) tail on every sidebar poll.
        needs_run_settings = bool(log_revision is not None and s.run_settings_log_revision != log_revision)
        needs_history_scan = bool(s.last_chat_ts is None and log_exists and s.log_path is not None and (not s.last_chat_history_scanned))
        updated_ts = float(s.last_chat_ts) if isinstance(s.last_chat_ts, (int, float)) else float(s.start_ts)
        recent_cwd_dirty = recent_cwd_dirty or store.note_recent_cwd(s.cwd, updated_ts)
        queue_len = 0
        queue_recovery = False
        if isinstance(queues, Mapping):
            q0 = queues.get(s.session_id)
            if isinstance(q0, list):
                queue_len = len(q0)
                queue_recovery = bool(s.commit_unknown_send) or _queue_has_recovery_item(q0)
        sidebar_state = store.sidebar_state_for_session(s.session_id, active_session_ids=active_ids, now_ts=now_ts)
        priority_offset = sidebar_state.priority_offset
        snooze_until = sidebar_state.snooze_until
        dependency_session_id = sidebar_state.dependency_session_id
        sidebar_dirty = sidebar_dirty or sidebar_state.dirty
        blocked = dependency_session_id is not None
        snoozed = sidebar_snoozed(
            snoozed_indefinitely=sidebar_state.snoozed_indefinitely,
            snooze_until=snooze_until,
            now_ts=now_ts,
        )
        priority = listing_priority(
            now_ts=now_ts,
            updated_ts=updated_ts,
            priority_offset=priority_offset,
            blocked=blocked,
            snoozed=snoozed,
            half_life_seconds=priority_half_life_seconds,
            bucket_seconds=priority_bucket_seconds,
        )
        try:
            cwd_path: Path | None = resolve_session_cwd(s.cwd)
        except ValueError:
            cwd_path = None
        matching_subagents = (
            active_subagent_runs.get(str(s.log_path), ())
            if get_agent_backend(s.agent_backend).capabilities.subagent_source == "pi" and s.log_path is not None
            else active_subagent_runs.get(s.thread_id, ())
            if get_agent_backend(s.agent_backend).capabilities.subagent_source == "codex" and s.thread_id
            else active_subagent_runs.get(s.thread_id, ())
            if get_agent_backend(s.agent_backend).capabilities.subagent_source == "cc" and s.owned and s.thread_id
            else ()
        )
        rows.append(
            build_active_session_row(
                ActiveSessionRowFacts(
                    session_id=s.session_id,
                    thread_id=s.thread_id,
                    pid=s.codex_pid,
                    broker_pid=s.broker_pid,
                    agent_backend=s.agent_backend,
                    oar_runtime=s.oar_runtime,
                    owned=s.owned,
                    transport=s.transport,
                    cwd=s.cwd,
                    start_ts=s.start_ts,
                    updated_ts=updated_ts,
                    log_path=s.log_path,
                    log_exists=log_exists,
                    needs_run_settings=needs_run_settings,
                    needs_history_scan=needs_history_scan,
                    state_busy=bool(s.busy),
                    interrupted_idle=bool(s.interrupted_idle),
                    broker_queue_len=int(s.queue_len),
                    last_send_boundary_active=bool(s.last_send_boundary_active),
                    last_send_log_path=s.last_send_log_path,
                    last_send_log_size=s.last_send_log_size,
                    queue_len=int(queue_len),
                    queue_recovery=bool(queue_recovery),
                    pending_attachment=store.attachment_resource(s.session_id)["pending"],
                    attachments_revision=store.attachment_resource(s.session_id)["revision"],
                    staged_attachments=store.staged_attachments_for_session(s.session_id),
                    commit_unknown_send=s.commit_unknown_send if isinstance(s.commit_unknown_send, dict) else None,
                    send_verdict=s.send_verdict,
                    runtime_error=s.runtime_error,
                    token=s.token,
                    thinking=int(s.meta_thinking),
                    thinking_tokens=int(s.meta_thinking_tokens),
                    tools=int(s.meta_tools),
                    system=int(s.meta_system),
                    unattended_enabled=unattended_enabled,
                    unattended_request=unattended_request,
                    unattended_cooldown_minutes=unattended_cooldown_minutes,
                    unattended_remaining_injections=unattended_remaining_injections,
                    alias=alias,
                    draft_updated_ts=draft_updated_ts,
                    review_comments_rev=store.review_comment_store.rev(store.review_comments, s.session_id),
                    files=list(files),
                    cwd_path=cwd_path,
                    model_provider=s.model_provider,
                    preferred_auth_method=s.preferred_auth_method,
                    provider_choice=provider_choice_for_settings(
                        model_provider=s.model_provider,
                        preferred_auth_method=s.preferred_auth_method,
                    ),
                    model=s.model,
                    reasoning_effort=s.reasoning_effort,
                    service_tier=s.service_tier,
                    tmux_session=s.tmux_session,
                    tmux_window=s.tmux_window,
                    launch_id=s.launch_id,
                    spawn_nonce=s.spawn_nonce,
                    priority_offset=priority_offset,
                    snooze_until=snooze_until,
                    snoozed_indefinitely=sidebar_state.snoozed_indefinitely,
                    dependency_session_id=dependency_session_id,
                    time_priority=priority.time_priority,
                    base_priority=priority.base_priority,
                    final_priority=priority.final_priority,
                    blocked=blocked,
                    snoozed=snoozed,
                    lost=bool(s.lost),
                    pi_thinking_command=bool(s.pi_thinking_command),
                    session_name_control=bool(s.session_name_control),
                    backend_session_name=s.backend_session_name,
                    slash_commands=list(s.slash_commands),
                    unread_count=max(0, int(s.unread_count)),
                    subagents_running=len(matching_subagents),
                    subagent_details=[dict(run) for run in matching_subagents if isinstance(run, Mapping)],
                    run_settings_log_revision=log_revision,
                )
            )
        )
    return ActiveSessionSnapshot(rows=rows, files_dirty=files_dirty, sidebar_dirty=sidebar_dirty, recent_cwd_dirty=recent_cwd_dirty)


def build_launch_attempt_rows(
    *,
    records: Iterable[dict[str, Any]],
    hidden_failure_ids: set[str],
    active_launch_ids: set[str],
    active_spawn_nonces: set[str],
    row_from_record: Callable[[dict[str, Any]], dict[str, Any] | None],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        row = row_from_record(record)
        if row is None:
            continue
        if row["session_id"] in hidden_failure_ids:
            continue
        launch_id = row.get("launch_id")
        if isinstance(launch_id, str) and launch_id and launch_id in active_launch_ids:
            continue
        nonce = row.get("spawn_nonce")
        if isinstance(nonce, str) and nonce and nonce in active_spawn_nonces:
            continue
        rows.append(row)
    return rows


def build_orphan_recovery_rows(
    *,
    active_session_ids: set[str],
    commit_unknown_sends: Mapping[Any, Any],
    queues: Mapping[Any, Any],
    existing_session_ids: set[str],
    now_ts: float,
    unattended_default_idle_minutes: int,
    unattended_default_max_injections: int,
) -> list[dict[str, Any]]:
    direct_unknowns = {
        str(sid): dict(record)
        for sid, record in commit_unknown_sends.items()
        if str(sid) not in active_session_ids and isinstance(record, dict)
    }
    orphan_queues = {
        str(sid): list(queue)
        for sid, queue in queues.items()
        if str(sid) not in active_session_ids
        and isinstance(queue, list)
        and (str(sid) in direct_unknowns or _queue_has_recovery_item(queue))
    }
    rows: list[dict[str, Any]] = []
    for sid in sorted(set(direct_unknowns) | set(orphan_queues)):
        if sid in existing_session_ids:
            continue
        direct_record = direct_unknowns.get(sid) or {}
        queue = orphan_queues.get(sid) or []
        ts = _orphan_recovery_ts(direct_record, queue, now_ts=now_ts)
        rows.append(
            {
                "session_id": sid,
                "thread_id": sid,
                "pid": 0,
                "broker_pid": 0,
                "agent_backend": "codex",
                "owned": False,
                "transport": None,
                "cwd": "recovery needed",
                "start_ts": ts,
                "updated_ts": ts,
                "log_path": None,
                "queue_len": len(queue),
                "pending_attachment": False,
                "commit_unknown_send": bool(direct_record),
                "commit_unknown_send_text": _commit_unknown_text(direct_record),
                "commit_unknown_send_ts": _commit_unknown_created_ts(direct_record),
                "token": None,
                "thinking": 0,
                "tools": 0,
                "system": 0,
                "unattended_enabled": False,
                "unattended_request": "",
                "unattended_cooldown_minutes": unattended_default_idle_minutes,
                "unattended_remaining_injections": unattended_default_max_injections,
                "alias": "Recovery needed",
                "draft_updated_ts": 0.0,
                "review_comments_rev": 0.0,
                "files": [],
                "model_provider": None,
                "preferred_auth_method": None,
                "provider_choice": "openai-api",
                "model": None,
                "reasoning_effort": None,
                "service_tier": None,
                "tmux_session": None,
                "tmux_window": None,
                "launch_id": None,
                "spawn_nonce": None,
                "priority_offset": 0.0,
                "snooze_until": None,
                "snoozed_indefinitely": False,
                "dependency_session_id": None,
                "time_priority": 1.0,
                "base_priority": 1.0,
                "final_priority": 1.0,
                "blocked": False,
                "snoozed": False,
                "busy": False,
                "git_branch": None,
                "orphan_recovery": True,
                "transcript_state": "failed",
            }
        )
    return rows


def build_public_session_row(staged_row: Mapping[str, Any], *, git_branch: str | None, busy: bool) -> dict[str, Any]:
    row = dict(staged_row)
    for key in _PRIVATE_LISTING_KEYS:
        row.pop(key, None)
    row["staged_attachments"] = public_staged_attachments(row.get("staged_attachments") or [])
    row["git_branch"] = git_branch
    row["busy"] = bool(busy)
    return row


# Rendered sidebar group order. The browser renders these as blocks in this
# order and never reorders rows inside a block, so this rank is part of the
# ordering contract rather than a presentation detail: `Waiting` and `Later`
# rows both carry final_priority 0, which would otherwise interleave them.
SIDEBAR_GROUP_RANKS = {"now": 0, "waiting": 1, "later": 2}


def sidebar_group_key(row: Mapping[str, Any]) -> str:
    """The rendered sidebar group of one listing row.

    Precedence is blocked → snoozed → now, matching the client's partition: a
    session waiting on a dependency is deferred even if it is also snoozed.
    """
    if row.get("blocked"):
        return "waiting"
    if row.get("snoozed"):
        return "later"
    return "now"


def sidebar_group_rank(row: Mapping[str, Any]) -> int:
    return SIDEBAR_GROUP_RANKS[sidebar_group_key(row)]


def sort_session_rows(rows: list[dict[str, Any]]) -> None:
    """Sort rows into rendered sidebar order, in place.

    This is the single ordering authority for the sidebar: the browser renders
    this array order verbatim, and the tmux window mirror
    (`tmux_order.window_targets`) consumes the same order, so priority, snooze,
    dependency and recency are resolved in exactly one place.

    Key order is (group rank, -final_priority, -updated_ts, -start_ts,
    session_id); the id tiebreak keeps the order total, which the tmux mirror
    depends on to detect that nothing changed.
    """
    rows.sort(
        key=lambda item: (
            sidebar_group_rank(item),
            -float(item.get("final_priority", 0.0)),
            -float(item.get("updated_ts", item.get("start_ts", 0.0))),
            -float(item.get("start_ts", 0.0)),
            str(item.get("session_id", "")),
        )
    )
