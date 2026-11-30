"""Attachment revision lineage: monotonic across a lost envelope, and one store
authority for the session's pending flag.

The incident these pin: a developer's unit-test run replaced the live
`staged_attachments.json` with a test payload, the next server restart loaded it,
and every session's revision counter restarted near 0. Browsers keep the last
revision they acknowledged and reject older listings, so uploads committed
server-side while the browser dropped the chip (`upload already removed or
sent`) and every send answered 409 until the counter climbed back past the
browser's copy.
"""
import json
from pathlib import Path

from codoxear.session_store import SessionStore, SessionStorePaths, attachment_revision_tick


class Clock:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def __call__(self) -> float:
        return self.seconds


def staged_path(root: Path, session_id: str, name: str) -> str:
    directory = root / 'uploads' / session_id
    directory.mkdir(parents=True, exist_ok=True)
    return str(directory / name)


def paths(root: Path) -> SessionStorePaths:
    return SessionStorePaths(
        **{name: root / (name + '.json') for name in (
            'aliases', 'sidebar_meta', 'hidden_sessions', 'files', 'queues', 'pending_attachments',
            'commit_unknown_sends', 'recent_cwds', 'unattended', 'staged_attachments')},
        uploads_root=root / 'uploads', drafts=root / 'drafts.json',
    )


def store(root: Path, clock: Clock) -> SessionStore:
    return SessionStore(
        paths=paths(root), file_history_max=5, recent_cwd_max=5,
        unattended_default_idle_minutes=5, unattended_default_max_injections=5,
        clean_alias=lambda x: x, clean_priority_offset=lambda x: x, clean_snooze_until=lambda x: x,
        clean_dependency_session_id=lambda x: x, clean_recent_cwd=lambda x: x,
        clean_commit_unknown_send_record=lambda x: x, now=clock,
    )


def test_tick_is_wall_clock_and_never_repeats():
    assert attachment_revision_tick(1_700_000_000_000) == 1_700_000_000_000
    # A clock that stands still still advances: two mutations never collide.
    assert attachment_revision_tick(1_700_000_000_000, 1_700_000_000_000) == 1_700_000_000_001
    # A clock that jumps forward is followed.
    assert attachment_revision_tick(1_700_000_009_000, 1_700_000_000_005) == 1_700_000_009_000


def test_revision_after_lost_envelope_stays_above_the_acknowledged_copy(tmp_path):
    clock = Clock(1_700_000_000.0)
    live = store(tmp_path, clock)
    live.add_staged_attachment('broker-1', {'id': 'a1', 'display_name': 'x.png', 'filename': 'x.png', 'path': staged_path(tmp_path, 'broker-1', 'x.png'), 'size': 1, 'created_ts': 1.0})
    acknowledged = live.attachment_snapshot('broker-1')['attachments_revision']
    assert acknowledged >= 1_700_000_000_000

    # The envelope is replaced by a test payload (the clobber), and the process
    # restarts a few seconds later.
    (tmp_path / 'staged_attachments.json').write_text(json.dumps(
        {"version": 2, "sessions": {"s1": {"revision": 0, "pending": False, "uploads": {}, "attachments": []}}}))
    clock.seconds = 1_700_000_004.0
    restarted = store(tmp_path, clock)
    restarted.load_persistent_state()

    # Every listing the restarted server serves is newer than what the browser
    # acknowledged, so the browser accepts it and drops its stale chip state.
    assert restarted.attachment_snapshot('broker-1')['attachments_revision'] > acknowledged
    restarted.add_staged_attachment('broker-1', {'id': 'a2', 'display_name': 'y.png', 'filename': 'y.png', 'path': staged_path(tmp_path, 'broker-1', 'y.png'), 'size': 1, 'created_ts': 2.0})
    assert restarted.attachment_snapshot('broker-1')['attachments_revision'] > restarted.attachment_revision_baseline()
    # The clobbered session's counter (persisted as 0) is lifted to the fresh
    # lineage by its next mutation instead of reviving 0.
    restarted.advance_attachments('s1', pending=True)
    assert restarted.attachment_snapshot('s1')['attachments_revision'] >= 1_700_000_004_000
    assert restarted.attachment_snapshot('s1')['pending_attachment'] is True


def test_loaded_counter_is_advanced_by_a_mutation_even_when_the_clock_is_behind(tmp_path):
    clock = Clock(1_700_000_000.0)
    live = store(tmp_path, clock)
    live.add_staged_attachment('s1', {'id': 'a1', 'display_name': 'x', 'filename': 'x', 'path': staged_path(tmp_path, 's1', 'x'), 'size': 1, 'created_ts': 1.0})
    live.save_staged_attachments()
    revision = live.attachment_snapshot('s1')['attachments_revision']
    # A restore from a backup carries revisions ahead of the restored clock.
    clock.seconds = 1_000_000.0
    restored = store(tmp_path, clock)
    restored.load_persistent_state()
    restored.remove_staged_attachment('s1', 'a1')
    assert restored.attachment_snapshot('s1')['attachments_revision'] == revision + 1


def test_loaded_low_revision_is_lifted_to_the_boot_clock_before_any_mutation(tmp_path):
    # The live incident: the clobbered envelope still lists the real session
    # at revision 0. The first listing after restart, before any upload, must
    # already outrank the revision the browser acknowledged before the clobber.
    (tmp_path / 'staged_attachments.json').write_text(json.dumps(
        {"version": 2, "sessions": {"broker-1": {"revision": 0, "pending": False, "uploads": {}, "attachments": []}}}))
    clock = Clock(1_700_000_000.0)
    restarted = store(tmp_path, clock)
    restarted.load_persistent_state()
    assert restarted.attachment_snapshot('broker-1')['attachments_revision'] >= 1_700_000_000_000
