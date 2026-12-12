from __future__ import annotations

from pathlib import Path
import json
import re
from typing import Any, Callable, Iterable

from .agent_backend import get_agent_backend, normalize_agent_backend
from .session_log_paths import is_pi_subagent_session_log_path


def resume_candidate_from_log(
    log_path: Path,
    *,
    agent_backend: str = "pi",
    read_session_meta: Callable[..., dict[str, Any]],
) -> dict[str, Any] | None:
    backend_name = normalize_agent_backend(agent_backend)
    capabilities = get_agent_backend(backend_name).capabilities
    if capabilities.exclude_pi_subagent_paths and is_pi_subagent_session_log_path(log_path):
        return None
    meta = read_session_meta(log_path, agent_backend=backend_name)
    session_id = meta.get("id")
    cwd = meta.get("cwd")
    if not isinstance(session_id, str) or not session_id:
        return None
    if not isinstance(cwd, str) or not cwd:
        return None
    try:
        stat = log_path.stat()
        updated_ts = float(stat.st_mtime)
    except FileNotFoundError:
        return None
    except Exception:
        updated_ts = 0.0
    git_branch = ""
    return {
        "session_id": session_id,
        "cwd": cwd,
        "log_path": str(log_path),
        "updated_ts": updated_ts,
        "timestamp": meta.get("timestamp"),
        "git_branch": git_branch,
        "agent_backend": backend_name,
    }


def list_resume_candidates_for_cwd(
    cwd: str,
    *,
    agent_backend: str = "pi",
    limit: int = 12,
    iter_session_logs: Callable[..., Iterable[Path]],
    resume_candidate_from_log_func: Callable[..., dict[str, Any] | None],
) -> list[dict[str, Any]]:
    backend_name = normalize_agent_backend(agent_backend)
    cwd_resolved = str(Path(cwd).expanduser().resolve())
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for log_path in iter_session_logs(agent_backend=backend_name):
        try:
            row = resume_candidate_from_log_func(log_path, agent_backend=backend_name)
        except Exception:
            continue
        if not isinstance(row, dict):
            continue
        session_id = row.get("session_id")
        row_cwd = row.get("cwd")
        if not (isinstance(session_id, str) and session_id):
            continue
        if not (isinstance(row_cwd, str) and row_cwd == cwd_resolved):
            continue
        if session_id in seen:
            continue
        out.append(row)
        seen.add(session_id)
        if len(out) >= limit:
            break
    return out


def resume_preview_from_text(text: str, *, max_chars: int = 120) -> str:
    lines = [line.strip() for line in text.splitlines()]
    compact = " ".join(line for line in lines if line)
    compact = re.sub(r"\s+", " ", compact).strip()
    if len(compact) <= max_chars:
        return compact
    head = compact[: max_chars - 1].rstrip()
    cut = head.rfind(" ")
    if cut >= max_chars * 0.6:
        head = head[:cut].rstrip()
    return head + "..."


def is_scaffold_user_text(text: str) -> bool:
    cleaned = text.strip()
    return cleaned.startswith("# AGENTS.md instructions") or cleaned.startswith("<environment_context>")


def first_user_message_preview_from_log(
    log_path: Path,
    *,
    pi_user_text: Callable[[dict[str, Any]], str | None],
    max_scan_bytes: int = 256 * 1024,
) -> str:
    try:
        with log_path.open("rb") as handle:
            total = 0
            for raw in handle:
                total += len(raw)
                if total > max_scan_bytes:
                    break
                try:
                    obj = json.loads(raw.decode("utf-8"))
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                if obj.get("type") == "message":
                    text = pi_user_text(obj) or ""
                elif obj.get("type") == "oar_event" and not obj.get("agentPath"):
                    body = obj.get("body")
                    if not isinstance(body, dict) or body.get("kind") not in ("turn_started", "user_message"):
                        continue
                    text = body.get("input") if isinstance(body.get("input"), str) else ""
                else:
                    continue
                if not text or is_scaffold_user_text(text):
                    continue
                return resume_preview_from_text(text)
    except FileNotFoundError:
        return ""
    return ""
