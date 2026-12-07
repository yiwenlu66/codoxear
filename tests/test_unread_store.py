"""Behavioural contract for completed-reply unread counts.

Every case drives the real classifier over real synthetic backend rows and
asserts the observable count, not the implementation. The distinctions that
matter here are the ones the transcript itself makes: one unread per completed
top-level assistant reply, nothing for commentary/tools/thinking/subagent/
aborted/error output, pre-introduction history starts read, and an
acknowledged horizon is monotone per transcript and clamped to complete
records.
"""

import json
import os
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pytest

from codoxear.unread_index import UnreadRegistry
from codoxear.rollout_jsonl import _committed_jsonl_boundary as committed_record_boundary
from codoxear.unread_store import ReadHorizon
from codoxear.unread_store import UnreadStore
from codoxear.unread_store import transcript_key


def _write(rows, path):
    with path.open("a", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")


def _pi_assistant(text, *, stop="stop", thinking=0, tools=0):
    content = []
    for index in range(thinking):
        content.append({"type": "thinking", "thinking": f"t{index}"})
    for index in range(tools):
        content.append({"type": "toolCall", "id": f"call-{index}", "name": "bash", "arguments": {}})
    content.append({"type": "text", "text": text})
    return {"type": "message", "timestamp": "2026-01-01T00:00:00Z", "message": {"role": "assistant", "stopReason": stop, "content": content}}


def _pi_user(text):
    return {"type": "message", "timestamp": "2026-01-01T00:00:00Z", "message": {"role": "user", "content": [{"type": "text", "text": text}]}}


def _cc_assistant(text, *, stop_reason="end_turn", tools=()):
    content = []
    for tool_id in tools:
        content.append({"type": "tool_use", "id": tool_id, "name": "Read", "input": {}})
    content.append({"type": "text", "text": text})
    return {"type": "assistant", "timestamp": "2026-01-01T00:00:00Z", "message": {"role": "assistant", "stop_reason": stop_reason, "content": content}}


def _cc_user(text):
    return {"type": "user", "timestamp": "2026-01-01T00:00:00Z", "message": {"role": "user", "content": text}}


def _cc_tool_result(tool_id):
    return {"type": "user", "timestamp": "2026-01-01T00:00:00Z", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": "ok"}]}}


def _codex_message(text, *, phase="final_answer", via="event_msg"):
    if via == "event_msg":
        return {"type": "event_msg", "timestamp": "2026-01-01T00:00:00Z", "payload": {"type": "agent_message", "message": text, "phase": phase}}
    return {
        "type": "response_item",
        "timestamp": "2026-01-01T00:00:01Z",
        "payload": {"type": "message", "role": "assistant", "phase": phase, "content": [{"type": "output_text", "text": text}]},
    }


# Every synthetic row is timestamped 2026-01-01, so these epochs select the
# feature-introduction rule directly: 0 makes every transcript "born after the
# cutoff", a far-future value makes every existing transcript "historical".
_NEW = 0.0
_HISTORICAL = 2_000_000_000.0


class _Log:
    """One synthetic transcript plus the registry that indexes it."""

    def __init__(self, root: Path, *, backend="pi", thread="thread-1", epoch_ts=_NEW):
        self.backend = backend
        self.thread = thread
        self.path = root / f"{backend}-{thread}.jsonl"
        self.path.touch()
        self.store = UnreadStore(root / "session_unread.json")
        self.registry = UnreadRegistry(self.store, epoch_ts=epoch_ts)

    def append(self, *rows):
        _write(rows, self.path)
        return self.advance()

    def advance(self, session_id="sid"):
        return self.registry.advance_session(
            agent_backend=self.backend,
            thread_id=self.thread,
            log_path=self.path,
            session_id=session_id,
        )

    def ack(self, pos, session_id="sid"):
        return self.registry.acknowledge(
            agent_backend=self.backend,
            thread_id=self.thread,
            log_path=self.path,
            pos=pos,
            session_id=session_id,
        )

    def cursor(self):
        """A live-cursor position equal to the current file extent."""
        return self.path.stat().st_size


class TestCompletedReplyCounting(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_history_that_predates_the_cutoff_is_baseline_read(self):
        log = _Log(self.root, epoch_ts=_HISTORICAL)
        log.append(_pi_user("old question"), _pi_assistant("old answer"))
        self.assertEqual(log.advance(), 0, "pre-cutoff history produces no migration badge")

        log.append(_pi_user("new question"), _pi_assistant("new answer"))
        self.assertEqual(log.advance(), 1)

    def test_transcript_born_after_the_cutoff_counts_its_first_reply(self):
        """A fresh session's first reply must not be swallowed by the baseline."""
        log = _Log(self.root)
        log.append(_pi_user("question"), _pi_assistant("first answer"))
        self.assertEqual(log.advance(), 1)

    def test_pi_fresh_session_whose_file_appears_with_its_first_reply(self):
        """Pi creates the session file only at its first assistant row."""
        log = _Log(self.root)
        log.path.unlink()
        self.assertEqual(log.advance(), 0, "an unbound transcript counts nothing")

        _write([_pi_assistant("first answer")], log.path)
        self.assertEqual(log.advance(), 1, "the observed-unbound -> first-bind reply is unread")

    def test_new_session_completing_before_its_first_listing_is_unread(self):
        log = _Log(self.root)
        _write([_pi_user("question"), _pi_assistant("answer")], log.path)
        self.assertEqual(log.advance(), 1)

    def test_pi_new_transcript_after_a_read_history_counts_its_own_replies(self):
        old = _Log(self.root, epoch_ts=_HISTORICAL, thread="thread-old")
        old.append(_pi_user("q"), _pi_assistant("a"))
        self.assertEqual(old.advance(), 0)

        replacement = _Log(self.root, epoch_ts=_NEW, thread="thread-new")
        _write([_pi_assistant("a")], replacement.path)
        self.assertEqual(replacement.advance(), 1, "a transcript born after the cutoff is new activity")

    def test_resumed_historical_transcript_counts_only_appended_replies(self):
        """A resume replays old history but only new replies are unread."""
        log = _Log(self.root, epoch_ts=_HISTORICAL)
        _write([_pi_user("old q"), _pi_assistant("old a")], log.path)
        self.assertEqual(log.advance(), 0)
        # Resume appends to the same transcript: the new reply counts.
        _write([_pi_user("new q"), _pi_assistant("new a")], log.path)
        self.assertEqual(log.advance(), 1)

    def test_unbound_old_header_does_not_hide_first_post_epoch_reply(self):
        log = _Log(self.root)
        _write([{"type": "session", "timestamp": _NEW + 100},
                {**_pi_user("old unfinished question"), "timestamp": _NEW + 150}], log.path)
        log.registry = UnreadRegistry(log.store)
        epoch = log.store.epoch()
        self.assertEqual(log.registry.advance_session(agent_backend="pi", thread_id="", log_path=None), 0)
        _write([{**_pi_assistant("first post-introduction reply"), "timestamp": epoch + 1}], log.path)
        self.assertEqual(log.advance(), 1)

    def test_mixed_unseen_transcript_after_restart_uses_persisted_epoch(self):
        log = _Log(self.root, epoch_ts=None)
        epoch = log.store.epoch()
        # All native row timestamps and mtime are in the past when the next
        # process starts. Its own startup time cannot be the migration boundary.
        old, new = epoch - 100, epoch + 10
        _write([{"type": "session", "timestamp": old},
                {**_pi_user("old question"), "timestamp": old},
                {**_pi_assistant("old answer"), "timestamp": old},
                {**_pi_user("new question"), "timestamp": new},
                {**_pi_assistant("new answer"), "timestamp": new}], log.path)
        with patch("codoxear.unread_store.time.time", return_value=epoch + 60):
            log.registry = UnreadRegistry(UnreadStore(log.store.path))
        self.assertEqual(log.registry.epoch_ts, epoch)
        self.assertEqual(log.advance(), 1)
        self.assertTrue(log.ack(log.cursor()))
        self.assertEqual(log.advance(), 0)

    def test_migration_cutoff_preserves_cc_open_tool_context(self):
        log = _Log(self.root, epoch_ts=None, backend="cc")
        epoch = log.store.epoch()
        _write([{**_cc_user("look it up"), "timestamp": epoch - 2},
                {**_cc_assistant("checking", stop_reason="tool_use", tools=("tool-1",)), "timestamp": epoch - 1},
                {**_cc_assistant("still working"), "timestamp": epoch + 1},
                {**_cc_tool_result("tool-1"), "timestamp": epoch + 2},
                {**_cc_assistant("answer"), "timestamp": epoch + 3}], log.path)
        self.assertEqual(log.advance(), 1)

    def test_pi_commentary_tool_use_and_thinking_are_not_unread(self):
        log = _Log(self.root)
        log.advance()
        log.append(
            _pi_user("do work"),
            _pi_assistant("tool or thinking turn", stop="toolUse", tools=1),
            _pi_assistant("still working", stop="toolUse"),
            _pi_assistant("mid-turn commentary", stop="toolUse", thinking=1),
        )
        self.assertEqual(log.advance(), 0)
        log.append(_pi_assistant("done"))
        self.assertEqual(log.advance(), 1)

    def test_pi_aborted_turn_is_not_unread(self):
        log = _Log(self.root)
        log.advance()
        log.append(_pi_user("go"), _pi_assistant("half an answer", stop="aborted"))
        self.assertEqual(log.advance(), 0)

    def test_pi_error_turn_without_visible_text_is_not_unread(self):
        log = _Log(self.root)
        log.advance()
        log.append(
            _pi_user("go"),
            {"type": "message", "message": {"role": "assistant", "stopReason": "error", "errorMessage": "boom", "content": []}},
        )
        self.assertEqual(log.advance(), 0)

    def test_pi_error_turn_with_visible_partial_text_is_not_completed(self):
        log = _Log(self.root)
        log.advance()
        log.append(
            _pi_user("go"),
            {"type": "message", "message": {"role": "assistant", "stopReason": "error", "errorMessage": "boom", "content": [{"type": "text", "text": "partial output before the failure"}]}},
        )
        self.assertEqual(log.advance(), 0)

    def test_codex_duplicate_transport_rows_count_as_one_reply(self):
        log = _Log(self.root, backend="codex", thread="codex-thread")
        log.advance()
        log.append(_codex_message("the answer", via="event_msg"), _codex_message("the answer", via="response_item"))
        self.assertEqual(log.advance(), 1)

    def test_codex_commentary_phase_is_not_unread(self):
        log = _Log(self.root, backend="codex", thread="codex-thread")
        log.advance()
        log.append(_codex_message("I will look at the files", phase="commentary"))
        self.assertEqual(log.advance(), 0)

    def test_cc_split_assistant_blocks_count_one_reply(self):
        """CC writes one logical reply as a text row plus tool_use rows."""
        log = _Log(self.root, backend="cc", thread="cc-thread")
        log.advance()
        log.append(_cc_user("read the file"))
        log.append(_cc_assistant("Let me read that.", stop_reason="tool_use", tools=("tool-1",)))
        log.append(_cc_tool_result("tool-1"))
        self.assertEqual(log.advance(), 0, "a tool-use block opens a pending turn")
        log.append(_cc_assistant("Here is the answer.", stop_reason="end_turn"))
        self.assertEqual(log.advance(), 1)

    def test_cc_end_turn_while_tool_pending_is_commentary(self):
        log = _Log(self.root, backend="cc", thread="cc-thread")
        log.advance()
        log.append(_cc_user("go"), _cc_assistant("working", stop_reason="tool_use", tools=("tool-1",)))
        log.advance()
        # No tool_result yet: a text row that ends its message is still inside
        # the pending tool turn, exactly as the transcript renders it.
        log.append(_cc_assistant("almost", stop_reason="end_turn"))
        self.assertEqual(log.advance(), 0)

    def test_subagent_commentary_rows_are_not_unread(self):
        log = _Log(self.root)
        log.advance()
        log.append({"type": "custom_message", "customType": "subagent_control_notice", "timestamp": "2026-01-01T00:00:00Z", "content": "subagent finished"})
        self.assertEqual(log.advance(), 0)

    def test_multiple_completed_replies_accumulate(self):
        log = _Log(self.root)
        log.advance()
        for index in range(3):
            log.append(_pi_user(f"q{index}"), _pi_assistant(f"a{index}"))
        self.assertEqual(log.advance(), 3)


class TestReadHorizon(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_ack_drops_only_replies_at_or_before_the_horizon(self):
        log = _Log(self.root)
        log.advance()
        log.append(_pi_user("q1"), _pi_assistant("a1"))
        log.advance()
        first_cursor = log.cursor()
        log.append(_pi_user("q2"), _pi_assistant("a2"))
        self.assertEqual(log.advance(), 2)

        self.assertTrue(log.ack(first_cursor))
        self.assertEqual(log.advance(), 1, "the second reply is still unread")

    def test_ack_beyond_counted_replies_still_suppresses_later_scanning(self):
        """A client may acknowledge a horizon the scanner has not reached yet."""
        log = _Log(self.root)
        log.advance()
        _write([_pi_user("q1"), _pi_assistant("a1")], log.path)
        horizon = log.cursor()
        self.assertTrue(log.ack(horizon), "ack applies before the reply is indexed")
        self.assertEqual(log.advance(), 0)

    def test_ack_is_monotone_and_survives_a_restart(self):
        log = _Log(self.root)
        log.advance()
        log.append(_pi_user("q1"), _pi_assistant("a1"))
        log.advance()
        horizon = log.cursor()
        self.assertTrue(log.ack(horizon))
        self.assertFalse(log.ack(horizon), "a repeat acknowledgement is a no-op")

        # A new process: same transcript, same file generation.
        restarted = UnreadRegistry(UnreadStore(self.root / "session_unread.json"))
        self.assertEqual(
            restarted.advance_session(agent_backend="pi", thread_id="thread-1", log_path=log.path),
            0,
            "the acknowledged horizon survives the restart",
        )
        log.append(_pi_user("q2"), _pi_assistant("a2"))
        self.assertEqual(restarted.advance_session(agent_backend="pi", thread_id="thread-1", log_path=log.path), 1)

    def test_unacknowledged_replies_survive_a_restart(self):
        log = _Log(self.root)
        log.advance()
        log.append(_pi_user("q1"), _pi_assistant("a1"))
        self.assertEqual(log.advance(), 1)

        restarted = UnreadRegistry(UnreadStore(self.root / "session_unread.json"))
        self.assertEqual(restarted.advance_session(agent_backend="pi", thread_id="thread-1", log_path=log.path), 1)

    def test_an_lower_acknowledgement_cannot_regress_a_newer_one(self):
        log = _Log(self.root)
        log.advance()
        log.append(_pi_user("q1"), _pi_assistant("a1"))
        log.advance()
        first = log.cursor()
        log.append(_pi_user("q2"), _pi_assistant("a2"))
        log.advance()
        second = log.cursor()

        self.assertTrue(log.ack(second))
        self.assertFalse(log.ack(first), "a concurrent stale device cannot move it back")
        self.assertEqual(log.advance(), 0)

    def test_concurrent_acknowledgements_are_monotone_on_disk(self):
        log = _Log(self.root)
        log.append(_pi_assistant("a1"))
        first = log.cursor()
        log.append(_pi_user("q2"), _pi_assistant("a2"))
        second = log.cursor()
        log.append(_pi_user("q3"), _pi_assistant("a3"))
        ready = Barrier(2)

        def ack(pos):
            ready.wait(timeout=5)
            return log.ack(pos)

        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = [workers.submit(ack, pos) for pos in (first, second)]
            self.assertTrue(futures[1].result(timeout=5))
            futures[0].result(timeout=5)
        log.registry = UnreadRegistry(UnreadStore(log.store.path))
        self.assertEqual(log.advance(), 1)

    def test_oversized_partial_at_first_observation_survives_read_through(self):
        log = _Log(self.root, epoch_ts=None)
        epoch = log.store.epoch()
        _write([{**_pi_assistant("old"), "timestamp": epoch - 1}], log.path)
        old_end = log.cursor()
        partial = json.dumps({**_pi_assistant("z" * 800_000), "timestamp": epoch + 1}).encode()
        with log.path.open("ab") as out:
            out.write(partial[:-5])
        partial_cursor = log.cursor()
        self.assertEqual(log.advance(), 0)
        self.assertFalse(log.ack(partial_cursor))
        self.assertEqual(committed_record_boundary(log.path, partial_cursor), old_end)
        with log.path.open("ab") as out:
            out.write(partial[-5:] + b"\n")
        self.assertEqual(log.advance(), 1)
        self.assertFalse(log.ack(partial_cursor), "the old snapshot still cannot acknowledge the completed row")
        self.assertTrue(log.ack(log.cursor()))
        self.assertEqual(log.advance(), 0)

    def test_read_state_is_per_transcript_not_per_registry_session(self):
        log = _Log(self.root)
        log.advance(session_id="broker-1")
        log.append(_pi_user("q1"), _pi_assistant("a1"))
        log.advance(session_id="broker-1")
        log.ack(log.cursor(), session_id="broker-1")

        log.registry.forget_session("broker-1")
        # The broker registry id was replaced by a resume; the transcript is the
        # same file and the read state must follow it.
        self.assertEqual(log.advance(session_id="broker-9"), 0)
        # ...and a different transcript does not inherit it: its own completed
        # reply is unread regardless of the first transcript's acknowledgement.
        other = _Log(self.root, backend="pi", thread="thread-2")
        other.append(_pi_user("q"), _pi_assistant("a"))
        self.assertEqual(other.advance(), 1)

    def test_transcript_replacement_starts_at_zero_and_isolates_read_state(self):
        log = _Log(self.root)
        log.advance()
        log.append(_pi_user("q1"), _pi_assistant("a1"))
        log.append(_pi_user("q2"), _pi_assistant("a2"))
        self.assertEqual(log.advance(), 2)
        log.ack(log.cursor())

        # Pi /new: a new transcript id and file. The old horizon cannot apply,
        # so the replacement's own completed replies are unread on their own
        # terms (it is born after the cutoff).
        replacement = _Log(self.root, backend="pi", thread="thread-new")
        replacement.append(_pi_user("old"), _pi_assistant("old answer"))
        self.assertEqual(replacement.advance(), 1, "the old read horizon does not apply")
        replacement.append(_pi_user("q"), _pi_assistant("a"))
        self.assertEqual(replacement.advance(), 2)

    def test_truncated_generation_rebaselines(self):
        log = _Log(self.root)
        log.advance()
        log.append(_pi_user("q1"), _pi_assistant("a1"))
        self.assertEqual(log.advance(), 1)
        log.path.write_text("", encoding="utf-8")
        self.assertEqual(log.advance(), 0, "a shrunk file is a new epoch")
        log.append(_pi_user("q"), _pi_assistant("a"))
        self.assertEqual(log.advance(), 1)


@pytest.mark.parametrize("backend", ["pi", "codex", "cc"])
@pytest.mark.parametrize("acknowledged_replay", [False, True])
def test_rotation_keeps_old_unread_but_does_not_resurrect_read_replay(tmp_path, backend, acknowledged_replay):
    # Use the real search/discovery authority: the restart has not seen the
    # old binding, and the archived log may not yet have a stored horizon.
    thread = "12345678-1234-1234-1234-123456789abc"
    root = tmp_path / ("projects" if backend == "cc" else "sessions")
    root.mkdir()
    if backend == "codex":
        old, current = (root / f"rollout-2026-01-0{i}T00-00-00-{thread}.jsonl" for i in (1, 2))
    else:
        old, current = (root / f"{name}.jsonl" for name in ("old", "current"))

    def rows(turn, ts):
        if backend == "pi":
            return [{**_pi_user(turn), "id": turn + "-user", "timestamp": ts},
                    {**_pi_assistant("identical answer"), "id": turn + "-assistant", "timestamp": ts + 1}]
        if backend == "cc":
            return [{**_cc_user(turn), "uuid": turn + "-user", "sessionId": thread, "timestamp": ts},
                    {**_cc_assistant("identical answer"), "uuid": turn + "-assistant", "sessionId": thread, "timestamp": ts + 1}]
        return [{"type": "event_msg", "timestamp": ts, "payload": {"type": "user_message", "message": turn}},
                {**_codex_message("identical answer"), "timestamp": ts + 1},
                {**_codex_message("identical answer", via="response_item"), "timestamp": ts + 2}]

    def header(ts):
        return [{"type": "session", "id": thread, "timestamp": ts}] if backend == "pi" else []

    def advance(registry, path):
        return registry.advance_session(agent_backend=backend, thread_id=thread, log_path=path)

    def ack(registry, path, pos):
        return registry.acknowledge(agent_backend=backend, thread_id=thread, log_path=path, pos=pos)

    store_path = tmp_path / "read.json"
    registry = UnreadRegistry(UnreadStore(store_path), epoch_ts=100.0)
    history = rows("old", 150)
    _write(header(140) + history, old)
    os.utime(old, (175, 175))
    if acknowledged_replay:
        assert advance(registry, old) == 1
        assert ack(registry, old, old.stat().st_size)
    # Codex can replay the response_item without the event_msg copy, so use
    # that path to exercise cross-generation aliases for one logical reply.
    replay = ([history[0], history[-1]] if backend == "codex" else history) if acknowledged_replay else []
    # Native IDs distinguish separate turns even if their clocks coincide.
    new_ts = 201 if backend == "codex" else 150
    _write(header(200) + replay + rows("new", new_ts), current)
    os.utime(current, (205, 205))
    expected = 1 if acknowledged_replay else 2
    assert advance(registry, current) == expected
    registry = UnreadRegistry(UnreadStore(store_path), epoch_ts=100.0)
    assert advance(registry, old) == expected  # A stale broker row listed first.
    assert advance(registry, current) == expected

    cursor = current.stat().st_size
    _write(rows("raced", 206), current)
    # A delayed ack for the predecessor cannot change the successor; a
    # current ack covers its earlier conversation, but never its suffix.
    assert advance(registry, current) == expected + 1
    assert ack(registry, old, old.stat().st_size) is not acknowledged_replay
    assert advance(registry, current) == 2
    assert ack(registry, current, cursor)
    assert advance(registry, current) == 1
    assert advance(UnreadRegistry(UnreadStore(store_path), epoch_ts=100.0), current) == 1


def test_current_ack_through_rendered_prefix_clears_older_unread_before_indexing(tmp_path):
    store_path = tmp_path / "read.json"
    old, current = (tmp_path / f"{name}.jsonl" for name in ("old", "current"))
    _write([_pi_assistant("first generation pending")], old)
    registry = UnreadRegistry(UnreadStore(store_path), epoch_ts=100.0)
    args = {"agent_backend": "pi", "thread_id": "one"}
    assert registry.advance_session(**args, log_path=old) == 1
    _write([_pi_assistant("current shown")], current)
    cursor = current.stat().st_size
    _write([_pi_user("new request"), _pi_assistant("unseen suffix")], current)
    assert registry.acknowledge(**args, log_path=current, pos=cursor)
    assert registry.advance_session(**args, log_path=current) == 1
    assert UnreadRegistry(UnreadStore(store_path), epoch_ts=100.0).advance_session(**args, log_path=current) == 1


class TestCommittedHorizon(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "log.jsonl"

    def tearDown(self):
        self._tmp.cleanup()

    def test_partial_trailing_row_is_not_acknowledged(self):
        complete = json.dumps({"a": 1}) + "\n"
        self.path.write_text(complete + '{"a": 2', encoding="utf-8")
        size = self.path.stat().st_size
        self.assertEqual(committed_record_boundary(self.path, size), len(complete))

    def test_exact_record_boundary_is_returned_unchanged(self):
        complete = json.dumps({"a": 1}) + "\n"
        self.path.write_text(complete, encoding="utf-8")
        self.assertEqual(committed_record_boundary(self.path, len(complete)), len(complete))

    def test_no_complete_record_yields_zero(self):
        self.path.write_text('{"a": 1', encoding="utf-8")
        self.assertEqual(committed_record_boundary(self.path, self.path.stat().st_size), 0)

    def test_resumed_index_does_not_recount_a_horizon_straddling_reply(self):
        """A Codex duplicate pair split by the horizon must count once."""
        root = Path(self._tmp.name)
        log = _Log(root, backend="codex", thread="codex-thread")
        log.advance()
        answer = "the answer" * 75_000  # Longer than lookbehind and scan chunk budgets.
        log.append(_codex_message(answer, via="event_msg"))
        self.assertEqual(log.advance(), 1)
        between = log.cursor()
        log.append(_codex_message(answer, via="response_item"))
        log.ack(between)

        restarted = UnreadRegistry(UnreadStore(root / "session_unread.json"))
        self.assertEqual(
            restarted.advance_session(agent_backend="codex", thread_id="codex-thread", log_path=log.path),
            0,
            "the duplicate transport copy is still the same reply",
        )


class TestStoreShape(unittest.TestCase):
    def test_legacy_event_id_entries_are_ignored_and_regenerable(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "session_unread.json"
            path.write_text(json.dumps({"s1": "m2"}), encoding="utf-8")
            store = UnreadStore(path)
            self.assertEqual(store.horizons("s1"), (), "the dormant event-id shape carries no horizon")

            store.write(transcript_key("pi", "t1"), ReadHorizon(log_path="/tmp/x.jsonl", dev=1, ino=2, read_off=30))
            reloaded = UnreadStore(path)
            self.assertEqual(reloaded.horizons("pi:t1"), (ReadHorizon(log_path="/tmp/x.jsonl", dev=1, ino=2, read_off=30),))

    def test_unidentified_transcript_has_no_key(self):
        self.assertIsNone(transcript_key("pi", ""))
        self.assertIsNone(transcript_key("", "t"))


class _Handler:
    pass


def _route_deps(payload, responses, decode):
    from codoxear.session_routes import SessionRouteDeps

    return SessionRouteDeps(
        require_auth=lambda _handler: True,
        json_response=lambda _handler, status, body: responses.append((status, body)),
        json_response_with_etag=lambda *_args: None,
        read_json_body=lambda _handler: payload,
        read_body=lambda _handler, **_kwargs: b"direct",
        read_new_session_defaults=lambda: {}, tmux_available=lambda: False,
        tmux_session_name="", note_listing_generation=None, metrics_snapshot=lambda: {}, record_metric=lambda *_args: None,
        perf_counter=lambda: 0.0, normalize_agent_backend=lambda value, default: default,
        default_agent_backend="pi", resolve_dir_target=lambda *_args, **_kwargs: Path("."),
        describe_session_cwd=lambda _path: {}, list_resume_candidates_for_cwd=lambda *_args, **_kwargs: [],
        first_user_message_preview_from_log=lambda _path: "", parse_new_session_launch_request=lambda _obj: None,
        launch_request_validation_error=ValueError, session_launch_error=RuntimeError,
        decode_live_cursor=decode,
    )


class TestReadRoute(unittest.TestCase):
    def setUp(self):
        from codoxear.session_routes import _handle_read_post, _handle_unread_get

        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.log = _Log(self.root)
        self.log.advance()
        self.log.append(_pi_user("q"), _pi_assistant("a"))
        self.count = self.log.advance()
        self.session = SimpleNamespace(
            session_id="sid", thread_id="thread-1", agent_backend="pi", log_path=self.log.path,
            unread_count=self.count,
        )
        self.manager = SimpleNamespace(get_session=lambda _sid: self.session, _unread_index=self.log.registry)
        self._read_post = _handle_read_post
        self._unread_get = _handle_unread_get

    def tearDown(self):
        self._tmp.cleanup()

    def _post(self, payload, decode, responses):
        self._read_post(_Handler(), session_id="sid", manager=self.manager, deps=_route_deps(payload, responses, decode))

    def test_missing_cursor_never_means_read_latest(self):
        responses = []
        self._post({}, lambda _token, _session: 10 ** 9, responses)
        self.assertEqual(responses, [(400, {"error": "live_cursor required"})])
        self.assertEqual(self.log.advance(), 1, "the unread reply is untouched")

    def test_foreign_and_history_cursors_are_rejected_without_state_change(self):
        from codoxear.server import _decode_live_cursor, _encode_message_cursor

        old_binding = SimpleNamespace(thread_id="old-thread", log_path=self.log.path)
        for kind, binding in [("live", old_binding), ("history", self.session)]:
            responses = []
            cursor = _encode_message_cursor(kind=kind, session=binding, pos=self.log.cursor())
            self._post({"live_cursor": cursor}, _decode_live_cursor, responses)
            self.assertEqual(responses, [(409, {"error": "cursor_invalid"})])
        self.assertEqual(self.log.advance(), 1)

    def test_valid_cursor_acknowledges_and_listing_row_reports_zero(self):
        from codoxear.server import _decode_live_cursor, _encode_message_cursor

        responses = []
        cursor = _encode_message_cursor(kind="live", session=self.session, pos=self.log.cursor())
        self._post({"live_cursor": cursor}, _decode_live_cursor, responses)
        self.assertEqual(responses, [(200, {"ok": True, "applied": True})])
        self.assertEqual(self.log.advance(), 0)
        self.session.unread_count = 0
        responses.clear()
        self._unread_get(_Handler(), session_id="sid", manager=self.manager, deps=_route_deps({}, responses, lambda *_a: 0))
        self.assertEqual(responses, [(200, {"count": 0})])


if __name__ == "__main__":
    unittest.main()
