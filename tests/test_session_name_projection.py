from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from codoxear.session_default_name import default_session_name
from codoxear.session_name_projection import SessionNameProjection
from codoxear.session_name_projection import SessionNameProjectionDeps
from codoxear.session_name_projection import identity_key


class Harness:
    def __init__(self, *, backend: str = "pi", thread_id: str = "thread-1", control: bool = True) -> None:
        self.lock = threading.Lock()
        self.session = SimpleNamespace(
            agent_backend=backend,
            thread_id=thread_id,
            cwd="/home/tester/repo",
            sock_path=Path("/tmp/fake.sock"),
            log_path=Path("/tmp/fake.jsonl"),
            session_name_control=control,
            backend_session_name="",
        )
        self.sessions = {"s1": self.session}
        self.aliases: dict[str, str] = {}
        self.applied: dict[str, dict[str, Any]] = {}
        self.saves = 0
        self.calls: list[dict[str, Any]] = []
        self.replies: list[dict[str, Any]] = []
        self.alias_writes: list[tuple[str, str]] = []
        self.defaults_assigned: list[str] = []
        self.fail_next: list[Exception] = []
        self.now = 1000.0
        self.projection = SessionNameProjection(
            SessionNameProjectionDeps(
                lock=self.lock,
                sessions=lambda: self.sessions,
                alias_get=lambda sid: self.aliases.get(sid, ""),
                # Mirrors the store: an entry holding "" is an explicit user
                # clear; a missing key means nothing is known about the name.
                alias_cleared=lambda sid: self.aliases.get(sid) == "",
                alias_set=self._alias_set,
                alias_assign_default=self._alias_assign_default,
                sock_call=self._sock_call,
                applied=lambda: self.applied,
                set_applied=self._set_applied,
                save_applied=self._save,
                now=lambda: self.now,
                stderr=None,
            )
        )

    def _alias_set(self, session_id: str, name: str) -> str:
        self.alias_writes.append((session_id, name))
        cleaned = " ".join(name.split()).strip()
        self.aliases[session_id] = cleaned
        return cleaned

    def _alias_assign_default(self, session_id: str) -> str:
        """Mirrors the store: never overwrite an entry, number against live names."""
        if session_id in self.aliases:
            return self.aliases.get(session_id, "")
        session = self.sessions.get(session_id)
        if session is None:
            raise KeyError("unknown session")
        taken = []
        for sid, other in self.sessions.items():
            if sid == session_id:
                continue
            name = self.aliases.get(sid) or str(getattr(other, "backend_session_name", "") or "")
            if name:
                taken.append(name)
        name = default_session_name(getattr(session, "cwd", ""), taken)
        if name:
            self.aliases[session_id] = name
            self.defaults_assigned.append(name)
        return name

    def _sock_call(self, sock: Any, req: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        self.calls.append({"sock": sock, **req})
        if self.fail_next:
            raise self.fail_next.pop(0)
        if self.replies:
            return self.replies.pop(0)
        name = req.get("name", "")
        return {"ok": True, "backend": req.get("backend", "pi"), "name": name}

    def _set_applied(self, value: dict[str, dict[str, Any]]) -> None:
        self.applied = value

    def _save(self) -> None:
        self.saves += 1


def test_identity_key_is_backend_plus_transcript() -> None:
    assert identity_key("pi", "abc") == "pi:abc"
    assert identity_key("codex", "  abc  ") == "codex:abc"
    assert identity_key("", "abc") == ""
    assert identity_key("pi", "") == ""


def test_rename_is_projected_once_per_name() -> None:
    h = Harness()
    h.aliases["s1"] = "Alpha"

    first = h.projection.reconcile("s1")
    assert first["reason"] == "applied"
    assert h.calls == [{"sock": Path("/tmp/fake.sock"), "cmd": "name", "name": "Alpha", "thread_id": "thread-1"}]
    assert h.applied["pi:thread-1"] == {"state": "applied", "name": "Alpha", "attempts": 1, "ts": 1000.0, "control": True}

    second = h.projection.reconcile("s1")
    assert second["reason"] == "unchanged"
    assert len(h.calls) == 1  # a poll never re-appends the same title

    h.aliases["s1"] = "Beta"
    assert h.projection.reconcile("s1")["reason"] == "applied"
    assert [call["name"] for call in h.calls] == ["Alpha", "Beta"]

    h.aliases["s1"] = "Alpha"
    assert h.projection.reconcile("s1")["reason"] == "applied"
    assert [call["name"] for call in h.calls] == ["Alpha", "Beta", "Alpha"]


def test_removing_the_alias_projects_a_clear_and_stays_cleared() -> None:
    h = Harness()
    h.aliases["s1"] = "Alpha"
    h.projection.reconcile("s1")

    h.aliases["s1"] = ""  # explicit clear: the entry stays, holding nothing
    assert h.projection.reconcile("s1")["reason"] == "cleared"
    assert h.calls[-1]["name"] == ""
    assert h.applied["pi:thread-1"]["state"] == "cleared"

    # A stale backend title must not be re-adopted after the user cleared it.
    h.session.backend_session_name = "Alpha"
    assert h.projection.reconcile("s1")["reason"] == "cleared"
    assert h.alias_writes == []
    assert h.aliases == {"s1": ""}


def test_unsupported_is_retried_only_after_the_backend_advertises_control() -> None:
    h = Harness(control=False)
    h.aliases["s1"] = "Alpha"
    h.replies = [{"ok": False, "backend": "pi", "unsupported": True, "reason": "unsupported"}]
    assert h.projection.reconcile("s1")["reason"] == "unsupported"
    assert h.applied["pi:thread-1"]["state"] == "unsupported"

    # Unchanged capability: no repeated hammering.
    assert h.projection.reconcile("s1")["reason"] == "unsupported"
    assert len(h.calls) == 1

    # A bridge /reload flips the capability; the same name is now projected.
    h.session.session_name_control = True
    assert h.projection.reconcile("s1")["reason"] == "applied"
    assert len(h.calls) == 2


def test_transport_failure_backs_off_then_recovers() -> None:
    h = Harness()
    h.aliases["s1"] = "Alpha"
    h.fail_next = [OSError("broker down")]
    failed = h.projection.reconcile("s1")
    assert failed["ok"] is False
    assert failed["reason"] == "transport"
    assert h.applied["pi:thread-1"]["state"] == "failed"

    # Inside the first backoff window: no call.
    h.now += 1.0
    assert h.projection.reconcile("s1")["reason"] == "retry-later"
    assert len(h.calls) == 1

    # After it, the projection retries and lands.
    h.now += 5.0
    assert h.projection.reconcile("s1")["reason"] == "applied"
    assert len(h.calls) == 2


def test_pending_write_is_retried_until_the_backend_settles_it() -> None:
    # A pending projection is an intent the backend has not written yet (Claude
    # Code at the next idle, or a Pi bridge that was still booting). It must
    # stay retryable: recording it once and calling the name unchanged would pin
    # a title the backend never wrote.
    h = Harness(backend="cc")
    h.aliases["s1"] = "Alpha"
    h.replies = [{"ok": True, "backend": "cc", "pending": True}]
    assert h.projection.reconcile("s1")["reason"] == "pending"
    assert h.applied["cc:thread-1"]["state"] == "pending"
    # Inside the short pending window: no extra call.
    assert h.projection.reconcile("s1")["reason"] == "pending"
    assert len(h.calls) == 1
    # After it, the projection nudges the backend again and lands.
    h.now += 3.0
    h.replies = [{"ok": True, "backend": "cc", "name": "Alpha"}]
    assert h.projection.reconcile("s1")["reason"] == "applied"
    assert len(h.calls) == 2


def test_a_backend_that_never_settles_a_pending_name_falls_back_to_the_failure_backoff() -> None:
    h = Harness(backend="pi")
    h.aliases["s1"] = "Alpha"
    pending = {"pending": True, "backend": "pi", "reason": "pending", "thread_id": "thread-1"}
    reasons = []
    for _ in range(9):
        h.replies = [dict(pending)]
        reasons.append(h.projection.reconcile("s1")["reason"])
        h.now += 3.0
    # A backend that never settles degrades into the bounded failure backoff
    # instead of a nudge every 2 s forever.
    assert h.applied["pi:thread-1"]["state"] == "failed"
    assert h.applied["pi:thread-1"]["reason"] == "pending-timeout"
    assert reasons.count("pending") >= 1
    assert "retry-later" in reasons


def test_clear_the_backend_refuses_marks_the_identity_cleared() -> None:
    h = Harness(backend="codex")
    h.aliases["s1"] = "Alpha"
    h.projection.reconcile("s1")

    h.aliases["s1"] = ""  # the user cleared the name: an explicit empty entry
    h.replies = [{"ok": False, "backend": "codex", "reason": "unsupported-clear"}]
    assert h.projection.reconcile("s1")["reason"] == "unsupported-clear"
    assert h.applied["codex:thread-1"]["state"] == "cleared"

    # The old codex title still exists; it is not adopted back.
    h.session.backend_session_name = "Alpha"
    assert h.projection.reconcile("s1")["reason"] == "cleared"
    assert h.aliases == {"s1": ""}


def test_a_terminal_set_title_is_adopted_when_no_alias_exists() -> None:
    h = Harness()
    h.session.backend_session_name = "terminal name"
    result = h.projection.reconcile("s1")
    assert result["reason"] == "adopted"
    assert h.aliases == {"s1": "terminal name"}
    assert h.applied["pi:thread-1"] == {
        "state": "adopted",
        "name": "terminal name",
        "attempts": 0,
        "ts": 1000.0,
        "control": True,
    }
    # Adoption is a local write, not a round trip to the backend.
    assert h.calls == []
    assert h.projection.reconcile("s1")["reason"] == "unchanged"


def test_adoption_waits_for_a_bound_transcript() -> None:
    h = Harness(thread_id="")
    h.session.backend_session_name = "terminal name"
    assert h.projection.reconcile("s1")["reason"] == "no-thread"
    assert h.aliases == {}
    assert h.calls == []


def test_a_new_transcript_identity_receives_the_name_again() -> None:
    h = Harness()
    h.aliases["s1"] = "Alpha"
    h.projection.reconcile("s1")
    assert len(h.calls) == 1

    # Pi /new: same registry session and alias, new transcript.
    h.session.thread_id = "thread-2"
    assert h.projection.reconcile("s1")["reason"] == "applied"
    assert h.calls[-1]["thread_id"] == "thread-2"
    # The previous transcript is no longer the session's identity; its record
    # survives the hourly grace window, then is pruned (a stale key would only
    # cost one redundant push).
    assert set(h.applied) == {"pi:thread-1", "pi:thread-2"}


def test_pruning_drops_identities_no_longer_present() -> None:
    h = Harness()
    h.aliases["s1"] = "Alpha"
    h.projection.reconcile("s1")
    assert "pi:thread-1" in h.applied

    h.sessions.clear()
    h.aliases.clear()
    # Reconcile of an unknown session raises; a store for a live session prunes
    # every identity that is no longer present.
    try:
        h.projection.reconcile("s1")
    except KeyError:
        pass
    h.sessions["s2"] = SimpleNamespace(
        agent_backend="pi",
        thread_id="thread-9",
        sock_path=Path("/tmp/fake.sock"),
        log_path=None,
        session_name_control=True,
        backend_session_name="",
    )
    h.aliases["s2"] = "Gamma"
    assert h.projection.reconcile("s2")["reason"] == "applied"
    # A just-written record survives a transient unbound state; an hour-old
    # orphan is dropped.
    assert set(h.applied) == {"pi:thread-1", "pi:thread-9"}
    h.now += 3700.0
    h.aliases["s2"] = "Delta"
    assert h.projection.reconcile("s2")["reason"] == "applied"
    assert set(h.applied) == {"pi:thread-9"}


def test_a_missing_alias_never_erases_a_backend_title() -> None:
    """The incident: an empty alias *store* must not be read as a user clear.

    A name that was applied once and then vanished from the map (a lost save, a
    store that was never loaded) is indistinguishable from "the user removed it"
    unless the store records the clear itself. Erasing the backend title is
    irreversible — the recorded `cleared` state blocks re-adoption — so the only
    safe reading of a missing entry is "keep what is there and adopt it".
    """
    h = Harness(backend="pi")
    h.aliases["s1"] = "Alpha"
    h.replies = [{"ok": True, "backend": "pi", "name": "Alpha"}]
    assert h.projection.reconcile("s1")["reason"] == "applied"
    h.session.backend_session_name = "Alpha"  # the broker reports the title it now owns

    # The alias disappears without an explicit clear (what a lost save looks like).
    h.aliases.pop("s1")
    h.calls.clear()
    result = h.projection.reconcile("s1")
    assert result["reason"] in ("no-alias", "adopted")
    # No clear was pushed to the backend, no default renamed it, and the title was
    # not destroyed.
    assert h.calls == []
    assert h.defaults_assigned == []
    assert h.applied["pi:thread-1"]["state"] != "cleared"


def test_an_unnamed_session_receives_its_default_name() -> None:
    """A session nobody named is named from its cwd, and the backend hears it.

    The bug this closes: the sidebar showed the cwd while Pi's own session title
    stayed empty, so Pi's intercom / delegation identity fell back to a generated
    ``subagent-chat-<session id>`` label.
    """
    h = Harness()
    result = h.projection.reconcile("s1")
    assert result["reason"] == "applied"
    assert result["name"] == "repo"
    assert h.aliases == {"s1": "repo"}
    assert h.calls == [{"sock": Path("/tmp/fake.sock"), "cmd": "name", "name": "repo", "thread_id": "thread-1"}]
    # The name is recorded as ours, so a terminal title may still supersede it.
    assert h.applied["pi:thread-1"]["origin"] == "default"

    # It is assigned once: a second reconcile neither renames nor re-pushes.
    assert h.projection.reconcile("s1")["reason"] == "unchanged"
    assert len(h.calls) == 1
    assert h.defaults_assigned == ["repo"]


def test_default_names_are_numbered_against_live_sessions() -> None:
    h = Harness()
    h.sessions["s2"] = SimpleNamespace(
        agent_backend="pi",
        thread_id="thread-2",
        cwd="/home/tester/repo",
        sock_path=Path("/tmp/fake2.sock"),
        log_path=None,
        session_name_control=True,
        backend_session_name="",
    )
    assert h.projection.reconcile("s1")["name"] == "repo"
    assert h.projection.reconcile("s2")["name"] == "repo-2"
    assert h.aliases == {"s1": "repo", "s2": "repo-2"}


def test_a_terminal_title_outranks_an_assigned_default() -> None:
    """A default is a convenience, not a decision: the user's own title wins."""
    h = Harness()
    assert h.projection.reconcile("s1")["reason"] == "applied"
    assert h.aliases == {"s1": "repo"}

    h.session.backend_session_name = "typed in the terminal"
    result = h.projection.reconcile("s1")
    assert result["reason"] == "adopted"
    assert h.aliases == {"s1": "typed in the terminal"}
    # The adopted name is the alias now, so it is not re-pushed or re-adopted.
    calls = len(h.calls)
    assert h.projection.reconcile("s1")["reason"] == "unchanged"
    assert len(h.calls) == calls


def test_the_echoed_default_is_not_mistaken_for_a_terminal_title() -> None:
    """Creating a session sets the default, which the agent echoes back.

    A name then chosen in codoxear must win: the backend's observed title is
    codoxear's own default, not a title the user typed in the terminal, so
    adopting it would silently revert the rename.
    """
    h = Harness()
    assert h.projection.reconcile("s1")["reason"] == "applied"
    assert h.aliases == {"s1": "repo"}
    # The broker echoes the default it accepted into the session snapshot.
    h.session.backend_session_name = "repo"

    h.aliases["s1"] = "My Required Name"
    result = h.projection.reconcile("s1")
    assert result["reason"] == "applied", result
    assert h.aliases == {"s1": "My Required Name"}
    assert [call["name"] for call in h.calls] == ["repo", "My Required Name"]


def test_a_user_rename_does_not_yield_to_a_stale_backend_title() -> None:
    """Only a *default* yields. A name chosen in codoxear is the authority."""
    h = Harness()
    h.aliases["s1"] = "Mine"
    assert h.projection.reconcile("s1")["reason"] == "applied"

    h.session.backend_session_name = "something else"
    assert h.projection.reconcile("s1")["reason"] == "unchanged"
    assert h.aliases == {"s1": "Mine"}


def test_an_explicit_clear_never_earns_a_default() -> None:
    h = Harness()
    h.aliases["s1"] = "Alpha"
    h.projection.reconcile("s1")

    h.calls.clear()
    h.aliases["s1"] = ""  # what the user's rename-to-empty writes
    assert h.projection.reconcile("s1")["reason"] == "cleared"
    assert [call["name"] for call in h.calls] == [""]

    h.calls.clear()
    assert h.projection.reconcile("s1")["reason"] == "cleared"
    assert h.calls == []
    assert h.defaults_assigned == []
    assert h.aliases == {"s1": ""}


def test_a_failed_default_push_still_yields_to_a_terminal_title() -> None:
    """The backend may be unreachable when the default is assigned.

    A title the user then sets in the backend's own TUI must still win once it
    arrives, otherwise the retry would overwrite the name the user chose.
    """
    h = Harness()
    h.fail_next = [OSError("broker down")]
    assert h.projection.reconcile("s1")["ok"] is False
    assert h.applied["pi:thread-1"]["state"] == "failed"
    assert h.applied["pi:thread-1"]["origin"] == "default"

    h.session.backend_session_name = "typed in the terminal"
    assert h.projection.reconcile("s1")["reason"] == "adopted"
    assert h.aliases == {"s1": "typed in the terminal"}
    # The pending retry is gone: no default is pushed over the user's title.
    h.now += 400.0
    assert h.projection.reconcile("s1")["reason"] == "unchanged"
    assert [call["name"] for call in h.calls] == ["repo"]


def test_an_unsupported_default_push_still_yields_to_a_terminal_title() -> None:
    h = Harness(control=False)
    h.replies = [{"ok": False, "backend": "pi", "unsupported": True, "reason": "unsupported"}]
    assert h.projection.reconcile("s1")["reason"] == "unsupported"
    assert h.applied["pi:thread-1"]["origin"] == "default"

    h.session.backend_session_name = "typed in the terminal"
    assert h.projection.reconcile("s1")["reason"] == "adopted"
    assert h.aliases == {"s1": "typed in the terminal"}


def test_a_rename_during_a_rebind_is_recorded_under_the_named_transcript() -> None:
    """The intermittent rename failure, end to end at the projection boundary.

    The server's snapshot still says ``thread-1`` while the broker has rebound to
    ``thread-2``. The broker names its live conversation and reports
    ``thread-2``; the projection must record that identity, so the rename reads
    as applied and the snapshot converging afterwards costs no second push.
    """
    h = Harness(thread_id="thread-1")
    h.aliases["s1"] = "Alpha"
    h.replies = [{"ok": True, "backend": "pi", "name": "Alpha", "thread_id": "thread-2"}]

    result = h.projection.reconcile("s1")

    assert result == {"ok": True, "backend": "pi", "reason": "applied", "name": "Alpha"}
    assert h.applied["pi:thread-2"]["state"] == "applied"
    assert "pi:thread-1" not in h.applied

    # The server's refresh catches up to the broker's live transcript.
    h.session.thread_id = "thread-2"
    assert h.projection.reconcile("s1")["reason"] == "unchanged"
    assert len(h.calls) == 1


def test_an_old_broker_reply_without_a_thread_keeps_the_requested_identity() -> None:
    """Rolling deploy: a broker that predates the reply field still records."""
    h = Harness()
    h.aliases["s1"] = "Alpha"
    h.replies = [{"ok": True, "backend": "pi", "name": "Alpha"}]
    assert h.projection.reconcile("s1")["reason"] == "applied"
    assert h.applied["pi:thread-1"]["state"] == "applied"


def test_oar_unsupported_error_is_terminal_without_retry_or_error_log() -> None:
    import io
    from dataclasses import replace

    h = Harness(backend="oar", control=False)
    stream = io.StringIO()
    h.projection.deps = replace(h.projection.deps, stderr=stream)
    h.replies = [{"error": "unsupported"}]
    assert h.projection.reconcile("s1") == {"ok": False, "backend": "oar", "reason": "unsupported", "name": "repo"}
    record = h.applied["oar:thread-1"]
    assert (record["state"], record["attempts"], record["origin"]) == ("unsupported", 0, "default")
    for delay in (2, 15, 60, 3600):
        h.now += delay
        assert h.projection.reconcile("s1")["reason"] == "unsupported"
    assert len(h.calls) == 1
    assert stream.getvalue() == ""


def test_oar_prebind_registry_id_does_not_assign_default_or_drop_provenance() -> None:
    h = Harness(backend="oar", control=False, thread_id="s1")
    h.replies = [{"error": "unsupported"}]
    # Pre-bind (thread_id == session_id): must wait for oar_session_open rather
    # than stamping a default alias under the registry id.
    assert h.projection.reconcile("s1") == {"ok": True, "backend": "oar", "reason": "no-thread"}
    assert "s1" not in h.aliases
    assert h.applied == {}
    assert h.calls == []
    # Once the native thread id binds, default assignment records origin="default"
    # directly on the native thread key so snapshot remap can replace it.
    h.sessions["s1"].thread_id = "native-uuid-1"
    assert h.projection.reconcile("s1")["reason"] == "unsupported"
    assert h.aliases["s1"] == "repo"
    assert h.applied["oar:native-uuid-1"]["origin"] == "default"
    assert h.applied["oar:native-uuid-1"]["name"] == "repo"


def test_a_failure_keeps_its_reason_and_is_logged() -> None:
    """A failure self-heals on retry, so its reason must survive on the record
    and in the log -- otherwise the trigger is undiagnosable after the fact."""
    import io

    h = Harness()
    stream = io.StringIO()
    h.projection.deps = h.projection.deps.__class__(**{**h.projection.deps.__dict__, "stderr": stream})
    h.aliases["s1"] = "Alpha"
    h.replies = [{"ok": False, "backend": "pi", "reason": "transport", "detail": "bridge pid mismatch"}]

    result = h.projection.reconcile("s1")

    assert result["reason"] == "transport"
    record = h.applied["pi:thread-1"]
    assert record["state"] == "failed"
    assert record["reason"] == "transport"
    assert record["detail"] == "bridge pid mismatch"
    line = stream.getvalue()
    assert "pi:thread-1" in line and "reason=transport" in line and "bridge pid mismatch" in line
