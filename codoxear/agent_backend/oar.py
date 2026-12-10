from __future__ import annotations

from pathlib import Path

from ..app_dir_runtime import resolve_default_app_dir
from .base import AgentBackend


class OarBackend(AgentBackend):
    """Reserved adapter; the OAR host and transcript implementation come later."""

    def home(self, env: dict[str, str] | None = None) -> Path:
        return resolve_default_app_dir(legacy_warned=False).app_dir / "oar"
