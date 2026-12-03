import threading

from codoxear.review_comment_routes import ReviewCommentRouteDeps, handle_review_comments_get_route, handle_review_comments_post_route
from codoxear.review_comment_store import ReviewCommentStore
from codoxear.session_review_comments import SessionReviewCommentsCoordinator
from codoxear.server import _match_session_route


class Handler:
    def __init__(self, body=None):
        self.body = body
        self.unauthorized = False

    def _unauthorized(self):
        self.unauthorized = True


def test_routes_complete_state_and_errors():
    records = {}
    store = ReviewCommentStore(None)
    manager = SessionReviewCommentsCoordinator(threading.Lock(), lambda: {"s": object()}, lambda: records, lambda: store, lambda: None, now=lambda: 12)
    responses = []
    deps = ReviewCommentRouteDeps(lambda h: True, lambda h, status, body: responses.append((status, body)), lambda h: h.body)
    def post(body, sid="s"):
        handle_review_comments_post_route(Handler(body), path=f"/api/sessions/{sid}/review-comments", manager=manager, deps=deps, match_session_route=_match_session_route)
        return responses[-1]
    def get(sid="s"):
        handle_review_comments_get_route(Handler(), path=f"/api/sessions/{sid}/review-comments", manager=manager, deps=deps, match_session_route=_match_session_route)
        return responses[-1]
    assert get("missing")[0] == 404
    assert post({"ops": []}, "missing")[0] == 404
    assert post({"ops": [None]})[0] == 400
    # A malformed id is structural (400); 413 is reserved for content caps.
    assert post({"ops": [{"op": "delete", "id": "x" * 129}]})[0] == 400
    assert post({"ops": [{"op": "delete", "id": "bad id!"}]})[0] == 400
    assert post({"ops": [{"op": "upsert", "item": {"id": "one", "anchor": {}, "comment": "c" * 64001}}]})[0] == 413
    assert post({"ops": [{"op": "upsert", "item": {"id": "one", "anchor": {}, "comment": "a"}}]})[0] == 200
    status, result = post({"ops": [{"op": "upsert", "item": {"id": "two", "anchor": {}, "comment": "b"}}]})
    assert status == 200 and {x["id"] for x in result["items"]} == {"one", "two"}
    status, result = post({"ops": [{"op": "delete", "id": "one"}]})
    assert status == 200 and {x["id"]: x["deleted"] for x in result["items"]} == {"one": True, "two": False}
    assert get()[1] == result
    unauth = Handler()
    denied = ReviewCommentRouteDeps(lambda h: False, deps.json_response, deps.read_json_body)
    handle_review_comments_get_route(unauth, path="/api/sessions/s/review-comments", manager=manager, deps=denied, match_session_route=_match_session_route)
    assert unauth.unauthorized
