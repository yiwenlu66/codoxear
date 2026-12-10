from __future__ import annotations

from pathlib import Path
import json
import uuid
from typing import Any, Mapping

from ..app_dir_runtime import resolve_default_app_dir
from .base import AgentBackend


OAR_DEFAULT_RUNTIME = "antigravity"


class OarBackend(AgentBackend):
    """Headless host-backed OAR adapter."""

    def read_launch_defaults(self, paths: Any) -> dict[str, Any]:
        # Antigravity chooses its own model and effort unless the user supplies one.
        return self.fallback_launch_defaults()

    def fallback_launch_defaults(self) -> dict[str, Any]:
        return {"supports_tmux": self.capabilities.supports_tmux, "oar_runtime": OAR_DEFAULT_RUNTIME}

    def home(self, env: dict[str, str] | None = None) -> Path:
        return resolve_default_app_dir(legacy_warned=False).app_dir

    def sessions_dir(self, env=None):
        return self.home(env) / "sessions" / "oar"

    def session_id_from_log_path(self, log_path):
        try:
            header = self.read_session_header(log_path, read_default=lambda: None)
            return header.get("id") if header else None
        except (OSError, ValueError):
            return None

    def chat_event_from_log_row(self, obj: Mapping[str, Any], *, cc_pending_tool_ids: set[str] | None = None) -> dict[str, Any] | None:
        body = obj.get("body")
        if not isinstance(body, dict):
            return None
        kind = body.get("kind")
        if kind in ("compaction_start", "compaction_end", "compaction_started", "compaction_ended"):
            event = {"role": "system", "kind": "compaction"}
            if isinstance(obj.get("seq"), int):
                event["message_id"] = f"compaction:oar-{obj['seq']}"
        elif kind in ("text_delta", "user_message"):
            text = body.get("text" if kind == "text_delta" else "input")
            if not isinstance(text, str) or not text:
                return None
            event = {"role": "assistant" if kind == "text_delta" else "user", "text": text}
            if kind == "text_delta" and isinstance(obj.get("seq"), int):
                event["message_id"] = f"oar-{obj['seq']}"
        else:
            return None
        if isinstance(obj.get("ts"), (int, float)):
            event["ts"] = obj["ts"]
        return event

    def launch_argv(self, *, python_executable, spawn_cwd, app_dir, runtime, backend_args):
        if runtime != OAR_DEFAULT_RUNTIME:
            raise ValueError("unsupported OAR runtime: " + runtime)
        return [python_executable, "-m", "codoxear.oar_host", "--session-id", uuid.uuid4().hex,
                "--runtime", runtime, "--cwd", str(spawn_cwd), "--app-dir", str(app_dir), *backend_args]

    def build_launch_args(self, *, spawn_cwd, codex_trust_override, model_provider=None,
                          preferred_auth_method=None, model=None, reasoning_effort=None, service_tier=None):
        return (["--model", model] if model else []) + (["--effort", reasoning_effort] if reasoning_effort else [])

    def build_resume_args(self, *, resume_id, resume_row=None):
        return ["--resume", resume_id]

    def normalize_launch_request_options(self, obj, *, model, validation_error_type, **kwargs):
        for key in ("model_provider", "preferred_auth_method", "service_tier"):
            if obj.get(key) not in (None, ""):
                raise validation_error_type(f"{key} is not supported for oar")
        effort = obj.get("reasoning_effort")
        if effort is not None and not isinstance(effort, str):
            raise validation_error_type("reasoning_effort must be a string")
        return {"model_provider": None, "preferred_auth_method": None,
                "reasoning_effort": effort.strip() or None if effort else None, "service_tier": None}

    def read_run_settings_from_log(self, log_path, **kwargs):
        return None, None, None

    def run_settings_from_log_rows(self, objs, **kwargs):
        return None, None, None

    def read_session_header(self, log_path, *, read_default):
        with log_path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("type") == "oar_session_open":
                    return {"id": row.get("sessionId"), "cwd": row.get("cwd"), "timestamp": row.get("ts")}
        return None

    def is_session_log_path(self, path, *, sessions_dir=None):
        return path.suffix == ".jsonl" and (sessions_dir is None or path.is_relative_to(sessions_dir))
