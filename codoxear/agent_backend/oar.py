from __future__ import annotations

from pathlib import Path
import json
import os
import shutil
import uuid
from typing import Any, Mapping

from ..app_dir_runtime import resolve_default_app_dir
from .base import AgentBackend


OAR_DEFAULT_RUNTIME = "antigravity"
OAR_RUNTIME_SPECS = [
    {"id": "antigravity", "label": "Antigravity (agy)", "binary": "agy"},
    {"id": "claude", "label": "Claude Code", "binary": "claude"},
    {"id": "codex", "label": "Codex", "binary": "codex"},
    {"id": "codebuddy", "label": "CodeBuddy", "binary": "codebuddy"},
    {"id": "dsh", "label": "DeepSeek Harness", "binary": "dsh"},
    {"id": "grok", "label": "Grok", "binary": "grok"},
    {"id": "kimi", "label": "Kimi", "binary": "kimi"},
    {"id": "opencode", "label": "OpenCode", "binary": "opencode"},
    {"id": "qoder", "label": "Qoder", "binary": "qoder"},
    {"id": "qwen", "label": "Qwen", "binary": "qwen"},
]
OAR_SUPPORTED_RUNTIMES = tuple(spec["id"] for spec in OAR_RUNTIME_SPECS)
# Bridge-stamped origins of a turn that no human typed (an intercom delivery,
# an automation trigger). The turn is real agent work, but its input is not a
# request the user would restate.
OAR_INTERNAL_ORIGIN_KINDS = ("notification", "automation")


class OarBackend(AgentBackend):
    """Headless host-backed OAR adapter."""

    def read_launch_defaults(self, paths: Any) -> dict[str, Any]:
        # Runtime defaults remain native unless the user supplies a model/effort.
        # Listing must never boot Node or a CLI to discover installed runtimes.
        return self.fallback_launch_defaults()

    def fallback_launch_defaults(self) -> dict[str, Any]:
        path = os.pathsep.join((os.environ.get("PATH", os.defpath), str(Path.home() / ".local/bin")))
        override = os.environ.get("OAR_ANTIGRAVITY_BIN", "").strip()
        runtimes = []
        for spec in OAR_RUNTIME_SPECS:
            available = bool(shutil.which(spec["binary"], path=path))
            if spec["id"] == "antigravity" and override:
                available = available or bool(shutil.which(str(Path(override).expanduser()), path=path))
            runtimes.append({"id": spec["id"], "label": spec["label"], "available": available})
        runtimes.sort(key=lambda item: not item["available"])
        return {"supports_tmux": self.capabilities.supports_tmux,
                "oar_runtimes": runtimes,
                "oar_runtime": next((item["id"] for item in runtimes if item["available"]), OAR_DEFAULT_RUNTIME)}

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

    def chat_event_from_log_row(self, obj: Mapping[str, Any]) -> dict[str, Any] | None:
        if obj.get("type") == "oar_error":
            msg = obj.get("message")
            if not isinstance(msg, str) or not msg:
                return None
            ts = obj.get("ts")
            event: dict[str, Any] = {
                "role": "assistant",
                "message_class": "error",
                "text": msg,
                "message_id": f"oar-error-{ts or msg[:24]}",
            }
            if isinstance(ts, (int, float)) and not isinstance(ts, bool):
                event["ts"] = ts
            return event
        if obj.get("agentPath"):
            return None
        body = obj.get("body")
        if not isinstance(body, dict):
            return None
        kind = body.get("kind")
        if kind in ("compaction_start", "compaction_end", "compaction_started", "compaction_ended"):
            event = {"role": "system", "kind": "compaction"}
            if isinstance(obj.get("seq"), int) and not isinstance(obj.get("seq"), bool):
                event["message_id"] = f"compaction:oar-{obj['seq']}"
        elif kind == "turn_started":
            text = body.get("input")
            if not isinstance(text, str) or not text:
                return None
            event = {"role": "user", "text": text}
            request_id = body.get("requestId")
            seq = obj.get("seq")
            if isinstance(request_id, str) and request_id:
                event["message_id"] = f"oar-user-{request_id}"
            elif isinstance(seq, int) and not isinstance(seq, bool):
                event["message_id"] = f"oar-user-{seq}"
        elif kind in ("text_delta", "user_message"):
            text = body.get("text" if kind == "text_delta" else "input")
            if not isinstance(text, str) or not text:
                return None
            event = {"role": "assistant" if kind == "text_delta" else "user", "text": text}
            if kind == "text_delta" and isinstance(obj.get("seq"), int) and not isinstance(obj.get("seq"), bool):
                event["message_id"] = f"oar-{obj['seq']}"
        elif kind == "turn_ended":
            outcome = body.get("outcome")
            if not isinstance(outcome, dict):
                return None
            if outcome.get("kind") == "aborted":
                event = {"role": "assistant", "message_class": "info", "text": "Interrupted.",
                         "message_id": f"oar-aborted-{obj['seq']}"}
            elif outcome.get("kind") == "failed":
                err_text = outcome.get("message") or outcome.get("reason") or outcome.get("failure")
                if not err_text or not str(err_text).strip():
                    return None
                event = {"role": "assistant", "message_class": "error", "text": str(err_text)}
                if isinstance(obj.get("seq"), int) and not isinstance(obj.get("seq"), bool):
                    event["message_id"] = f"oar-turn-err-{obj['seq']}"
            else:
                return None
        else:
            return None
        origin = obj.get("origin")
        if event.get("role") == "user" and isinstance(origin, dict) and origin.get("kind") == "notification" and origin.get("source") == "intercom":
            from ..intercom_event import intercom_event

            ts = obj.get("ts")
            ts = ts if isinstance(ts, (int, float)) and not isinstance(ts, bool) else None
            seq = obj.get("seq")
            event_id = event.get("message_id") or (f"oar-intercom-{seq}" if isinstance(seq, int) and not isinstance(seq, bool) else None)
            return intercom_event(event["text"], ts, message_id=event_id)
        if event.get("role") == "user" and isinstance(origin, dict) and origin.get("kind") in OAR_INTERNAL_ORIGIN_KINDS:
            event["agent_internal_delivery"] = True
        if isinstance(obj.get("ts"), (int, float)) and not isinstance(obj.get("ts"), bool):
            event["ts"] = obj["ts"]
        return event

    def launch_argv(self, *, python_executable, spawn_cwd, app_dir, runtime, backend_args):
        if runtime not in OAR_SUPPORTED_RUNTIMES:
            raise ValueError(f"unsupported OAR runtime: {runtime}")
        return [python_executable, "-m", "codoxear.oar_host", "--session-id", uuid.uuid4().hex,
                "--runtime", runtime, "--cwd", str(spawn_cwd), "--app-dir", str(app_dir), *backend_args]

    def build_launch_args(self, *, spawn_cwd, model_provider=None,
                          preferred_auth_method=None, model=None, reasoning_effort=None, service_tier=None):
        return (["--model", model] if model else []) + (["--effort", reasoning_effort] if reasoning_effort else [])

    def build_resume_args(self, *, resume_id, resume_row=None):
        if isinstance(resume_row, Mapping):
            log_path = resume_row.get("log_path")
            if isinstance(log_path, str) and log_path.strip() and Path(log_path).expanduser().is_file():
                return ["--resume", resume_id, "--log-path", str(Path(log_path).expanduser())]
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
        del kwargs
        from ..rollout_jsonl import _read_jsonl_tail

        try:
            objs = _read_jsonl_tail(Path(log_path), 8 * 1024 * 1024)
        except OSError:
            return None, None, None
        return self.run_settings_from_log_rows(objs)

    def run_settings_from_log_rows(self, objs):
        model: str | None = None
        effort: str | None = None
        for obj in objs:
            if not isinstance(obj, dict):
                continue
            typ = obj.get("type")
            if typ == "oar_settings":
                m = obj.get("model")
                e = obj.get("effort")
                if isinstance(m, str) and m.strip():
                    model = m.strip()
                if isinstance(e, str) and e.strip():
                    effort = e.strip()
            elif typ == "oar_event" and not obj.get("agentPath"):
                body = obj.get("body")
                if not isinstance(body, dict):
                    continue
                kind = body.get("kind")
                if kind == "model":
                    m = body.get("model")
                    if isinstance(m, str) and m.strip():
                        model = m.strip()
                elif kind == "effort":
                    e = body.get("effort")
                    if isinstance(e, str) and e.strip():
                        effort = e.strip()
        return None, model, effort

    def read_session_header(self, log_path, *, read_default):
        with log_path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("type") == "oar_session_open":
                    return {"id": row.get("sessionId"), "cwd": row.get("cwd"), "timestamp": row.get("ts")}
        return None

    def is_session_log_path(self, path, *, sessions_dir=None):
        return path.suffix == ".jsonl" and (sessions_dir is None or path.is_relative_to(sessions_dir))
