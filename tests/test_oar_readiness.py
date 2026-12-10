import threading
from pathlib import Path

from codoxear.session_model import Session
from codoxear.session_readiness import SessionReadinessCoordinator


def test_oar_readiness_uses_control_not_log(tmp_path):
    log = tmp_path / "transcript.jsonl"
    log.write_text('{}\n')
    session = Session(session_id="s", thread_id="native", broker_pid=1, codex_pid=0, agent_backend="oar",
                      owned=True, start_ts=0, cwd=str(tmp_path), log_path=log, sock_path=tmp_path / "socket")
    def forbidden(*args):
        raise AssertionError("OAR state must not depend on transcript idleness")
    c = SessionReadinessCoordinator(lock=threading.Lock(), sessions=lambda: {"s": session},
        refresh_session_meta_if_sidecar_exists=lambda *a, **kw: None, get_state=lambda sid: {},
        log_size_or_none=forbidden, confirmed_send_boundary_unresolved_for_session=forbidden,
        idle_from_log=forbidden, queue_len=lambda sid: 0, not_ready_error=ValueError)
    for busy, ready, expected in [(False, False, False), (False, True, True), (True, True, False)]:
        status = c.runtime_status_from_state_and_log("s", {"busy": busy, "queue_len": 0, "ready": ready}, log)
        assert status.busy is busy
        assert status.remote_ready is expected
