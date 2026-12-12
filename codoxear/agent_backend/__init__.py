from __future__ import annotations

from pathlib import Path

from .base import AgentBackend, BackendCapabilities
from .oar import OarBackend
from .pi import PiBackend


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

OAR_BACKEND = OarBackend(
    name="oar",
    bin_env_var="OAR_NODE_BIN",
    home_env_var="OAR_HOME",
    default_bin="node",
    default_home_dirname="oar",
    sessions_relpath=("sessions", "oar"),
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
AGENT_BACKENDS: dict[str, AgentBackend] = {"pi": PI_BACKEND, "oar": OAR_BACKEND}
SUPPORTED_AGENT_BACKENDS = ("pi", "oar")
DEFAULT_AGENT_BACKEND = "pi"


def normalize_agent_backend(value: object, *, default: str = DEFAULT_AGENT_BACKEND) -> str:
    raw = str(value or "").strip().lower()
    if not raw:
        raw = default
    if raw not in AGENT_BACKENDS:
        allowed = ", ".join(sorted(AGENT_BACKENDS))
        raise ValueError(f"agent_backend must be one of {allowed}")
    return raw


def get_agent_backend(value: object, *, default: str = DEFAULT_AGENT_BACKEND) -> AgentBackend:
    return AGENT_BACKENDS[normalize_agent_backend(value, default=default)]


def infer_agent_backend_from_log_path(path: Path) -> str | None:
    if PI_BACKEND.is_session_log_path(path) or PI_BACKEND.is_session_log_path(
        path, sessions_dir=PI_BACKEND.sessions_dir()
    ):
        return "pi"
    if OAR_BACKEND.is_session_log_path(path, sessions_dir=OAR_BACKEND.sessions_dir()):
        return "oar"
    return None


__all__ = [
    "AGENT_BACKENDS",
    "AgentBackend",
    "BackendCapabilities",
    "DEFAULT_AGENT_BACKEND",
    "SUPPORTED_AGENT_BACKENDS",
    "OAR_BACKEND",
    "PI_BACKEND",
    "OarBackend",
    "PiBackend",
    "get_agent_backend",
    "normalize_agent_backend",
    "infer_agent_backend_from_log_path",
]
