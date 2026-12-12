from __future__ import annotations

import json
import os
from pathlib import Path

from codoxear.rollout_chat_batch import _extract_chat_events
from codoxear.util import scan_active_pi_subagents


CC_SESSION_ID = "11111111-2222-3333-4444-555555555555"


def _write_pi_status(root: Path, *, run_id: str, parent_log: Path, pid: int) -> None:
    status_dir = root / run_id
    status_dir.mkdir(parents=True)
    (status_dir / "status.json").write_text(
        json.dumps(
            {
                "runId": run_id,
                "sessionId": str(parent_log),
                "state": "running",
                "startedAt": 10,
                "pid": pid,
                "agent": "executor",
            }
        ),
        encoding="utf-8",
    )


def test_pi_subagent_indicator_requires_live_worker_and_excludes_progress_transcript(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "pi-runs"
    parent_log = tmp_path / "pi-parent.jsonl"
    parent_log.write_text("", encoding="utf-8")
    monkeypatch.setenv("CODEX_WEB_SUBAGENT_RUNS_ROOT", str(root))
    _write_pi_status(root, run_id="live", parent_log=parent_log, pid=os.getpid())
    _write_pi_status(root, run_id="stale", parent_log=parent_log, pid=999_999_999)

    runs = scan_active_pi_subagents(now_monotonic=100.0)
    assert [run["run_id"] for run in runs[str(parent_log)]] == ["live"]

    events, _meta, _flags, _diag = _extract_chat_events(
        [
            {
                "type": "custom_message",
                "customType": "subagent_control_notice",
                "id": "pi-progress-1",
                "timestamp": "2026-08-05T00:00:00Z",
                "content": "Subagent progress update: executor\nRun: live\nUPDATE: inspected the repository",
            }
        ]
    )
    assert events == []
