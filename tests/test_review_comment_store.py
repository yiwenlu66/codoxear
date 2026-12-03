import json
import pytest

from codoxear.review_comment_store import ReviewCommentStore, ReviewCommentStructureError


def item(ident="one", **changes):
    return {"id": ident, "source": "file", "path": "/a", "displayPath": "a", "kind": "text", "anchor": {}, "quote": "q", "location": "1", "comment": "hello", "createdAt": 12, **changes}


def test_revision_persistence_and_tombstones(tmp_path):
    path = tmp_path / "comments.json"
    store = ReviewCommentStore(path)
    records = {}
    first = store.apply(records, "s", [{"op": "upsert", "item": item()}], now_ts=12)
    store.save(records)
    records = ReviewCommentStore(path).load()
    second = store.apply(records, "s", [{"op": "delete", "id": "one"}, {"op": "delete", "id": "unknown"}], now_ts=1)
    assert second["rev"] > first["rev"]
    assert all(x["deleted"] for x in second["items"])
    store.save(records)
    records = store.load()
    third = store.apply(records, "s", [{"op": "upsert", "item": item(comment="again")}], now_ts=1)
    assert third["rev"] > second["rev"]
    assert {x["id"]: x["deleted"] for x in third["items"]} == {"one": False, "unknown": True}


@pytest.mark.parametrize("ops", [[None], [{"op": "delete"}], [{"op": "upsert", "item": None}], [{"op": "upsert", "item": item(anchor=[])}], [{"op": "bogus"}], [{"op": "delete", "id": "!"}], [{"op": "delete", "id": "x" * 129}], [{"op": "delete", "id": 5}], [{"op": "upsert", "item": item(id="bad id")}]])
def test_structure_errors(ops):
    with pytest.raises(ReviewCommentStructureError):
        ReviewCommentStore(None).apply({}, "s", ops, now_ts=1)


# Size caps are the only 413 path; a malformed id is structural (see above), so it
# must not be mixed into this table.
@pytest.mark.parametrize("change", [{"comment": "a" * 64001}, {"quote": "a" * 64001}, {"path": "a" * 4097}, {"displayPath": "a" * 4097}, {"location": "a" * 513}, {"anchor": {"x": "a" * 65536}}])
def test_field_caps(change):
    with pytest.raises(ValueError):
        ReviewCommentStore(None).apply({}, "s", [{"op": "upsert", "item": item(**change)}], now_ts=1)


def test_session_caps_are_atomic():
    store = ReviewCommentStore(None)
    records = {}
    with pytest.raises(ValueError):
        store.apply(records, "s", [{"op": "upsert", "item": item(str(i))} for i in range(201)], now_ts=1)
    assert records == {}
    with pytest.raises(ValueError):
        store.apply(records, "s", [{"op": "upsert", "item": item(str(i), comment="a" * 64000)} for i in range(17)], now_ts=1)
    assert records == {}


def test_corrupt_file_tolerance(tmp_path):
    path = tmp_path / "comments.json"
    path.write_text(json.dumps({"sessions": {"a": {"rev": "oops", "items": [None, {"id": "x", "deleted": True, "updated_ts": 1}, {"id": 4}]}, "b": 3}}))
    assert ReviewCommentStore(path).load() == {"a": {"rev": 0, "items": [{"id": "x", "deleted": True, "updated_ts": 1.0}]}}
