from __future__ import annotations

from pathlib import Path

from .base import AgentBackend, BackendCapabilities
from .cc import ClaudeCodeBackend
from .codex import CodexBackend
from .pi import PiBackend
from .oar import OarBackend


CODEX_BACKEND = CodexBackend(
    name="codex",
    bin_env_var="CODEX_BIN",
    home_env_var="CODEX_HOME",
    default_bin="codex",
    default_home_dirname=".codex",
    sessions_relpath=("sessions",),
    capabilities=BackendCapabilities(
        resume_style="subcommand",
        log_creation="eager",
        busy_authority="broker_latch",
        compaction_signal="codex_checkpoint",
        reasoning_effort_format="codex",
        token_model="codex_token_count",
        idle_source="log_scan",
        subagent_source="codex",
        send_verdict_arms=True,
        slash_commands_source="control",
        name_projection="app_server",
        settings_control="codex_app_server",
        supports_service_tier=True,
        resume_has_git_metadata=True,
        detach_tail_marker="To continue this session, run ",
        discover_open_log=True,
        coerce_main_thread_log=True,
        replay_busy_log_on_bind=True,
        supports_tmux=True,
        supports_headless=True,
        transcript_row_types=("event_msg", "response_item"),
        exposed_in_ui=True,
        display_name="Codex",
        logo_path="/static/logos/codex.svg",
    ),
)

PI_BACKEND = PiBackend(
    name="pi",
    bin_env_var="PI_BIN",
    home_env_var="PI_HOME",
    default_bin="pi",
    default_home_dirname=".pi",
    sessions_relpath=("agent", "sessions"),
    capabilities=BackendCapabilities(
        resume_style="session_flag",
        log_creation="deferred_first_assistant",
        busy_authority="broker_latch",
        compaction_signal="pi_compaction",
        reasoning_effort_format="pi",
        token_model="pi_usage",
        idle_source="log_scan",
        subagent_source="pi",
        send_verdict_arms=True,
        slash_commands_source="pi_bridge",
        name_projection="bridge",
        has_log_session_name=True,
        settings_control="pi_bridge",
        uses_pi_bridge_extension=True,
        approve_project_resources=True,
        preallocate_session_path=True,
        exclude_pi_subagent_paths=True,
        supports_tmux=True,
        supports_headless=True,
        transcript_row_types=("message", "custom_message", "active_long_running"),
        filters_harness_messages=True,
        exposed_in_ui=True,
        display_name="Pi",
        logo_path="/static/logos/pi.svg",
    ),
)

CC_BACKEND = ClaudeCodeBackend(
    name="cc",
    bin_env_var="CLAUDE_BIN",
    home_env_var="CLAUDE_CONFIG_DIR",
    default_bin="claude",
    default_home_dirname=".claude",
    sessions_relpath=("projects",),
    capabilities=BackendCapabilities(
        resume_style="resume_flag",
        log_creation="eager",
        busy_authority="broker_latch",
        compaction_signal="cc_boundary",
        reasoning_effort_format="cc",
        token_model="cc_usage",
        idle_source="cc_turn",
        subagent_source="cc",
        send_verdict_arms=True,
        slash_commands_source="builtin",
        name_projection="tui_command",
        has_log_session_name=True,
        settings_control="tui_command",
        resume_has_git_metadata=True,
        discover_open_log=True,
        supports_tmux=True,
        supports_headless=True,
        transcript_row_types=("user", "assistant", "system"),
        requires_pending_tool_context=True,
        exposed_in_ui=True,
        display_name="Claude",
        logo_path="/static/logos/cc.svg",
    ),
)

OAR_BACKEND = OarBackend(
    name="oar", bin_env_var="OAR_NODE_BIN", home_env_var="OAR_HOME",
    default_bin="node", default_home_dirname="oar", sessions_relpath=("sessions", "oar"),
    capabilities=BackendCapabilities(
        transcript_row_types=("oar_event", "oar_error"),
        reasoning_effort_format="native",
        supports_headless=True,
        exposed_in_ui=True,
        display_name="OAR",
        logo_path="/static/logos/oar.svg",
    ),
)

# Insertion order is also the order presented in the launch dialog.
_BACKENDS: dict[str, AgentBackend] = {
    backend.name: backend for backend in (PI_BACKEND, CODEX_BACKEND, CC_BACKEND, OAR_BACKEND)
}
SUPPORTED_AGENT_BACKENDS = tuple(_BACKENDS)


def normalize_agent_backend(value: object, *, default: str = "codex") -> str:
    raw = str(value or "").strip().lower()
    if not raw:
        raw = default
    if raw not in _BACKENDS:
        allowed = ", ".join(sorted(_BACKENDS))
        raise ValueError(f"agent_backend must be one of {allowed}")
    return raw


def get_agent_backend(value: object, *, default: str = "codex") -> AgentBackend:
    return _BACKENDS[normalize_agent_backend(value, default=default)]


def infer_agent_backend_from_log_path(path: Path) -> str | None:
    if CODEX_BACKEND.is_session_log_path(path):
        return "codex"
    if PI_BACKEND.is_session_log_path(path):
        return "pi"
    if CC_BACKEND.is_session_log_path(path):
        return "cc"
    if CC_BACKEND.is_session_log_path(path, sessions_dir=CC_BACKEND.sessions_dir()):
        return "cc"
    return None


__all__ = [
    "AgentBackend",
    "BackendCapabilities",
    "SUPPORTED_AGENT_BACKENDS",
    "OAR_BACKEND",
    "CodexBackend",
    "PiBackend",
    "ClaudeCodeBackend",
    "CODEX_BACKEND",
    "PI_BACKEND",
    "CC_BACKEND",
    "get_agent_backend",
    "normalize_agent_backend",
    "infer_agent_backend_from_log_path",
]
