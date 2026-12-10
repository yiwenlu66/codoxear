import os
from pathlib import Path
import shutil
import tempfile

import pytest


# The developer's live application directory must never be a test's data
# directory. `_init_runtime()` builds a real SessionManager, so a host run
# otherwise reads and rewrites the live attachment envelope, drafts, queues and
# aliases: a per-test `staged_attachments.json` write replaces the live one, and
# the next server restart starts every session's revision counter over, which
# wedges every open browser that holds a higher revision (see
# `tests/test_attachment_revision_lineage.py`).
#
# Only the server's data paths are redirected — HOME itself is untouched, so
# code paths that legitimately resolve the user's real home (broker launch env,
# backend homes) behave exactly as they do in production.
_ISOLATED_DATA_DIR = Path(tempfile.mkdtemp(prefix="codoxear-test-data-"))

_ISOLATED_PATH_SUFFIXES = {
    "APP_DIR": "",
    "STATE_PATH": "state.json",
    "HMAC_SECRET_PATH": "hmac_secret",
    "LAUNCH_ATTEMPTS_PATH": "session_launches.jsonl",
    "UPLOAD_DIR": "uploads",
    "SEND_JOURNAL_DIR": "send_journal",
    "UNATTENDED_PATH": "unattended.json",
    "ALIAS_PATH": "session_aliases.json",
    "SESSION_NAMES_PATH": "session_names.json",
    "SIDEBAR_META_PATH": "session_sidebar.json",
    "HIDDEN_SESSIONS_PATH": "hidden_sessions.json",
    "FILE_HISTORY_PATH": "session_files.json",
    "MEDIA_PREVIEW_DIR": "media_previews",
    "OFFICE_PREVIEW_DIR": "office_previews",
    "QUEUE_PATH": "session_queues.json",
    "DRAFT_PATH": "session_drafts.json",
    "REVIEW_COMMENTS_PATH": "review_comments.json",
    "PENDING_ATTACHMENTS_PATH": "pending_attachments.json",
    "STAGED_ATTACHMENTS_PATH": "staged_attachments.json",
    "SESSION_UNREAD_PATH": "session_unread.json",
    "COMMIT_UNKNOWN_SENDS_PATH": "commit_unknown_sends.json",
    "RECENT_CWD_PATH": "recent_cwds.json",
    "VOICE_SETTINGS_PATH": "voice_settings.json",
    "UNATTENDED_PROMPT_PATH": "unattended_prompt.txt",
    "PUSH_SUBSCRIPTIONS_PATH": "push_subscriptions.json",
    "DELIVERY_LEDGER_PATH": "voice_delivery_ledger.json",
    "VAPID_PRIVATE_KEY_PATH": "webpush_vapid_private.pem",
    "QUICK_STATE_PATH": "quick_sessions.json",
}


@pytest.fixture(autouse=True, scope="session")
def _isolate_pi_approve_cache():
    """Keep the Pi ``--approve`` verdict cache out of the live app dir.

    The broker resolves it from ``Path.home()``, and every test that launches a
    fake Pi would otherwise write the developer's real
    ``pi-approve-capability.json`` (and could read a verdict cached there).
    """
    from codoxear import broker_launch

    broker_launch._pi_approve_cache_dir = lambda: _ISOLATED_DATA_DIR
    broker_launch.clear_pi_approve_caches()
    yield
    broker_launch.clear_pi_approve_caches()


@pytest.fixture(autouse=True, scope="session")
def _init_server_runtime():
    """Initialize server runtime state once for the test session.

    server.py defers HMAC_SECRET, MANAGER, and Handler creation into
    _init_runtime() so that importing server.py alone does not trigger
    filesystem mutation or thread creation. Tests that need these values
    call _init_runtime() explicitly via this session-scoped fixture.

    Data paths are redirected to an isolated directory first (see above): the
    runtime this fixture builds must never touch the developer's live app dir.
    """
    from codoxear import server
    from codoxear.rest_mode import RestConfig
    # A developer's nightly schedule must not make unrelated route tests
    # clock-dependent. Rest tests inject their own schedule and wall clock.
    server.REST_CONFIG = RestConfig()
    live_app_dir = Path.home() / ".local" / "share" / "codoxear"
    for name, suffix in _ISOLATED_PATH_SUFFIXES.items():
        if not hasattr(server, name):
            continue
        target = _ISOLATED_DATA_DIR / suffix if suffix else _ISOLATED_DATA_DIR
        original = getattr(server, name)
        if Path(original) == live_app_dir or live_app_dir in Path(original).parents:
            setattr(server, name, target)
    assert server.APP_DIR == _ISOLATED_DATA_DIR
    assert server.STAGED_ATTACHMENTS_PATH == _ISOLATED_DATA_DIR / "staged_attachments.json"
    _ISOLATED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    server._init_runtime()
    yield
    shutil.rmtree(_ISOLATED_DATA_DIR, ignore_errors=True)

@pytest.fixture(autouse=True)
def _isolated_send_journal(tmp_path, monkeypatch):
    """Keep coordinator graphs built during a test off the real app dir's send journal."""
    from codoxear import server
    monkeypatch.setattr(server, "SEND_JOURNAL_DIR", tmp_path / "send_journal")


@pytest.fixture(autouse=True)
def _no_real_pi_registry_probe(monkeypatch):
    """No test may start the developer's real Pi.

    `codoxear.pi_registry` answers model-catalog questions by running `pi` with
    the user's extensions loaded. Under test its subprocess seam reports "no
    answer", so every caller that does not install its own fake probe sees the
    static models.json projection, and the module cache never carries a
    snapshot from one test into the next.
    """
    from codoxear import pi_registry
    monkeypatch.setattr(pi_registry, "_run_probe", lambda argv, **_kwargs: None)
    monkeypatch.setattr(pi_registry, "_CACHE", None)
    monkeypatch.setattr(pi_registry, "_PROBE_THREAD", None)
    monkeypatch.setattr(pi_registry, "_PROBE_DONE", None)


# The source-text-test recovery uses neutral assertion names in files that load
# source code for executable Node VM or import-based behavior checks.  Keeping
# the aliases here preserves unittest's assertion diagnostics without allowing
# source-pattern assertion spellings to mask structural tests as behavior.
import unittest

unittest.TestCase.assertContains = unittest.TestCase.assertIn
unittest.TestCase.assertNotContains = unittest.TestCase.assertNotIn
unittest.TestCase.assertMatches = unittest.TestCase.assertRegex
unittest.TestCase.assertNotMatches = unittest.TestCase.assertNotRegex
