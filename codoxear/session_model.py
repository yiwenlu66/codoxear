from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Session:
    session_id: str
    thread_id: str
    broker_pid: int
    codex_pid: int
    agent_backend: str
    owned: bool
    start_ts: float
    cwd: str
    log_path: Path | None
    sock_path: Path
    busy: bool = False
    queue_len: int = 0
    token: dict[str, Any] | None = None
    pi_thinking_command: bool = False
    # Live session-title control (bridge socket / typed app-server / native
    # command) and the backend's own recorded title, which is never the
    # authority but is adopted when the session has no alias.
    session_name_control: bool = False
    backend_session_name: str = ""
    slash_commands: list[dict[str, str]] = field(default_factory=list)
    last_turn_id: str | None = None
    last_chat_ts: float | None = None
    last_chat_history_scanned: bool = False
    # Completed-reply unread count. Its one writer is the manager's
    # ``UnreadRegistry`` (``_advance_unread_indexes``), which publishes from the
    # per-transcript log index on every listing pass; it is copied into the
    # public row, never recomputed from the count.
    unread_count: int = 0
    # Identity of the log last replayed for model/provider/effort settings.
    # Session-list polling replays run settings only after the file changes.
    run_settings_log_revision: tuple[int, int, int, int] | None = None
    # Ordered commit boundary for every shared registry field derived from the
    # bound JSONL log. The path/device/inode identity admits legitimate offset
    # resets after /new or rebind; revision/end reject late older requests.
    log_projection_identity: tuple[str, int, int] | None = None
    log_projection_revision: tuple[int, int, int, int] | None = None
    log_projection_end: int = 0
    meta_thinking: int = 0
    meta_thinking_tokens: int = 0
    # Codex token-count rows repeat a cumulative reasoning total. Keep the
    # last total separately from the visible per-episode counter so a new
    # snapshot can be safely differenced (including fork re-baselining).
    meta_codex_reasoning_total: int | None = None
    meta_tools: int = 0
    meta_system: int = 0
    # Persistent counting-window state for the incremental log scanner. This is
    # distinct from public/runtime busy: an opt-in queue can keep a session busy
    # across a completed turn while the next user row starts a fresh window.
    meta_turn_open: bool = False
    meta_log_off: int = 0
    delivery_log_off: int = 0
    idle_cache_log_off: int = -1
    idle_cache_value: bool | None = None
    queue_idle_since: float | None = None
    queue_sending_item_id: str | None = None
    model_provider: str | None = None
    preferred_auth_method: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    service_tier: str | None = None
    transport: str | None = None
    oar_runtime: str | None = None
    # Terminal runtime error reported by a control-socket state response
    # (OAR hosts: auth_error, spawn failure). None while the runtime is healthy.
    runtime_error: str | None = None
    tmux_session: str | None = None
    tmux_window: str | None = None
    launch_id: str | None = None
    spawn_nonce: str | None = None
    resume_session_id: str | None = None
    pending_attachment: bool = False
    commit_unknown_send: dict[str, Any] | None = None
    send_verdict: dict[str, Any] | None = None
    sync_send_supported: bool = False
    key_write_errors_supported: bool = False
    interrupted_idle: bool = False
    # Log byte offset captured when ``interrupted_idle`` last became True.
    # Content at or beyond this offset arrived after the interrupt was
    # confirmed by the broker, so it represents post-interrupt activity that
    # invalidates a stale interrupted-idle override. Reset to 0 when
    # ``interrupted_idle`` is cleared.
    interrupted_idle_log_off: int = 0
    # True after the log watcher proves a broker-reported interrupted-idle
    # state is stale. While this is set, repeated stale broker ``true`` polls
    # must not reactivate the override; a broker ``false`` or log/session reset
    # clears the suppression so a later fresh interrupt can record a new
    # baseline.
    interrupted_idle_suppressed: bool = False
    last_send_boundary_active: bool = False
    last_send_log_path: Path | None = None
    last_send_log_size: int | None = None
    # A dead broker removes the only PTY/control authority. Keep the session as
    # a non-interactive listing tombstone while the watchdog removes its stale
    # sidecar after grace.
    lost: bool = False
    lost_since: float | None = None
    # Pi extension-owned discovery/control; never inserted into broker registry.
    external: bool = False
    external_instance_id: str | None = None
