"""Discovery must publish the store's pending-attachment truth, never OR a stale true.

The session's `pending_attachment` flag gates the send precondition. If a
discovery pass could only ever set it, a send that retired the staged list (or a
clear, delete, or remap) would leave the flag pinned true: every later send then
answers 409 for an attachment the server no longer holds, and nothing can clear
it because discovery re-asserts the old value on its next pass.
"""
import threading
from pathlib import Path

from codoxear.session_discovery import DiscoveryRegistration
from codoxear.session_discovery_registry import SessionDiscoveryRegistryCoordinator
from codoxear.session_store import SessionStore, SessionStorePaths


class Clock:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def __call__(self) -> float:
        return self.seconds


def paths(root: Path) -> SessionStorePaths:
    return SessionStorePaths(
        **{name: root / (name + '.json') for name in (
            'aliases', 'sidebar_meta', 'hidden_sessions', 'files', 'queues', 'pending_attachments',
            'commit_unknown_sends', 'recent_cwds', 'unattended', 'staged_attachments')},
        uploads_root=root / 'uploads', drafts=root / 'drafts.json',
    )


def store(root: Path) -> SessionStore:
    return SessionStore(
        paths=paths(root), file_history_max=5, recent_cwd_max=5,
        unattended_default_idle_minutes=5, unattended_default_max_injections=5,
        clean_alias=lambda x: x, clean_priority_offset=lambda x: x, clean_snooze_until=lambda x: x,
        clean_dependency_session_id=lambda x: x, clean_recent_cwd=lambda x: x,
        clean_commit_unknown_send_record=lambda x: x, now=Clock(1_700_000_000.0),
    )


def staged_path(root: Path, session_id: str, name: str) -> str:
    directory = root / 'uploads' / session_id
    directory.mkdir(parents=True, exist_ok=True)
    return str(directory / name)


def _registration(session_id: str = 'broker-1') -> DiscoveryRegistration:
    return DiscoveryRegistration(
        session_id=session_id, thread_id='t1', broker_pid=11, codex_pid=12, agent_backend='pi', owned=False,
        transport='tmux', start_ts=100.0, cwd='/tmp', log_path=None, sock_path=Path('/tmp/broker-1.sock'),
        busy=False, queue_len=0, token=None, meta_log_off=0, model_provider=None, preferred_auth_method=None,
        model=None, reasoning_effort=None, service_tier=None, tmux_session=None, tmux_window=None,
        launch_id=None, spawn_nonce=None, resume_session_id=None, sync_send_supported=True,
        key_write_errors_supported=True, interrupted_idle=False,
    )


def test_discovery_mirrors_the_store_instead_of_pinning_a_stale_pending_flag(tmp_path):
    live = store(tmp_path)
    live.add_staged_attachment('broker-1', {'id': 'a1', 'display_name': 'x', 'filename': 'x', 'path': staged_path(tmp_path, 'broker-1', 'x'), 'size': 1, 'created_ts': 1.0})
    sessions = {}
    def pending() -> set[str]:
        return set(live.pending_attachment_ids)
    lock = threading.Lock()
    registry = SessionDiscoveryRegistryCoordinator(
        lock=lock, sessions=lambda: sessions, pending_attachment_ids=pending,
        commit_unknown_sends=lambda: {}, reset_log_caches=lambda _s, _o: None,
        record_launch_attempt=lambda _r: None, prune_stale_socket_without_metadata=lambda _s, _p: None,
        unhide_session=lambda _s: None, unlink_quiet=lambda _p: None,
        remember_recent_cwd=lambda *_a, **_k: False, save_recent_cwds=lambda: None,
    )
    registry.upsert_registration(_registration())
    assert sessions['broker-1'].pending_attachment is True
    # A send (or clear, delete, or remap) retires the flag in the store; the
    # next discovery pass must publish that, not OR the old value back in.
    live.clear_staged_attachments('broker-1')
    registry.upsert_registration(_registration())
    assert sessions['broker-1'].pending_attachment is False
