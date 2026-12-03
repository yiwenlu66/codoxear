import threading

from codoxear.review_comment_store import ReviewCommentStore
from codoxear.session_review_comments import SessionReviewCommentsCoordinator


def test_apply_saves_outside_the_session_lock():
    """A write must not re-acquire the manager's non-reentrant session lock.

    `SessionRegistry.lock` is a plain `threading.Lock`, and the real saver
    (`session_manager_store_attrs.save_dict_store_attr`) takes that same lock to
    snapshot the dict. Saving while the coordinator still holds it therefore
    deadlocks the only thread that can serve requests: the first POST never
    returns and every later request (including `GET /api/sessions`) blocks
    forever. Observed live in the Docker verifier before this was fixed.

    The coordinator must do its dict mutation under the session lock, release
    it, and only then save. A bounded join proves the whole apply returns; the
    worker is a daemon so a regression fails the assertion instead of hanging
    the suite.
    """
    session_lock = threading.Lock()
    records: dict = {}
    store = ReviewCommentStore(None)

    def save() -> None:
        # Mirrors save_dict_store_attr: same non-reentrant lock, same snapshot.
        with session_lock:
            snapshot = dict(records)
        assert "s" in snapshot

    coordinator = SessionReviewCommentsCoordinator(
        session_lock,
        lambda: {"s": object()},
        lambda: records,
        lambda: store,
        save,
        now=lambda: 12.0,
    )
    outcome: dict = {}

    def apply() -> None:
        outcome["result"] = coordinator.review_comments_apply(
            "s", [{"op": "upsert", "item": {"id": "one", "anchor": {}, "comment": "hi"}}]
        )

    worker = threading.Thread(target=apply, daemon=True)
    worker.start()
    worker.join(5.0)
    assert not worker.is_alive(), "review_comments_apply deadlocked on the session lock"
    assert outcome["result"]["rev"] > 0
    assert [item["id"] for item in outcome["result"]["items"]] == ["one"]
    assert "s" in records and records["s"]["rev"] == outcome["result"]["rev"]

    # The lock is free again: a read and a second write both complete.
    assert coordinator.review_comments_get("s")["rev"] == outcome["result"]["rev"]
    second = coordinator.review_comments_apply("s", [{"op": "delete", "id": "one"}])
    assert second["rev"] > outcome["result"]["rev"]
    assert second["items"][0]["deleted"] is True
