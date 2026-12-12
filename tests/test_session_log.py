import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from codoxear.util import (
    classify_session_log,
    find_new_session_log,
    find_session_log_for_session_id,
    read_session_meta_payload,
)


def _write_jsonl(path: Path, objs: list[dict]) -> None:
    path.write_text("".join(json.dumps(o) + "\n" for o in objs), encoding="utf-8")


def _header(session_id: str, cwd: str = "/x") -> dict:
    return {"type": "session", "id": session_id, "cwd": cwd, "timestamp": "2026-02-04T00:00:00Z"}


class TestSessionLogDiscovery(unittest.TestCase):
    def test_classify_main_and_read_pi_header(self) -> None:
        with TemporaryDirectory() as td:
            p = Path(td) / "session.jsonl"
            _write_jsonl(p, [_header("main")])
            self.assertEqual(classify_session_log(p, agent_backend="pi"), "main")
            self.assertEqual(read_session_meta_payload(p, agent_backend="pi")["id"], "main")

    def test_find_session_log_for_session_id(self) -> None:
        with TemporaryDirectory() as td:
            sessions = Path(td)
            nested = sessions / "--pi-work--"
            nested.mkdir(parents=True)
            p = nested / "session.jsonl"
            _write_jsonl(p, [_header("dd")])
            self.assertEqual(find_session_log_for_session_id(sessions, "dd", agent_backend="pi"), p)

    def test_find_new_session_log_filters_by_cwd(self) -> None:
        with TemporaryDirectory() as td:
            sessions = Path(td)
            root = sessions / "--pi-work--"
            root.mkdir(parents=True)
            pre = root / "pre.jsonl"
            other = root / "other.jsonl"
            want = root / "want.jsonl"
            _write_jsonl(pre, [_header("pre")])
            _write_jsonl(other, [_header("other", "/y")])
            _write_jsonl(want, [_header("want")])
            t0 = __import__("time").time()
            os.utime(pre, (t0 - 100, t0 - 100))
            os.utime(other, (t0 + 10, t0 + 10))
            os.utime(want, (t0 + 20, t0 + 20))

            found = find_new_session_log(
                sessions_dir=sessions,
                agent_backend="pi",
                cwd="/x",
                after_ts=t0,
                preexisting={pre},
                timeout_s=0.2,
            )
            self.assertEqual(found, ("want", want))

    def test_find_new_pi_session_log_can_exclude_other_candidates(self) -> None:
        with TemporaryDirectory() as td:
            sessions = Path(td)
            root = sessions / "--pi-work--"
            root.mkdir(parents=True)
            other = root / "other.jsonl"
            want = root / "want.jsonl"
            _write_jsonl(other, [_header("other")])
            _write_jsonl(want, [_header("want")])
            t0 = __import__("time").time()
            os.utime(other, (t0 + 10, t0 + 10))
            os.utime(want, (t0 + 20, t0 + 20))

            found = find_new_session_log(
                sessions_dir=sessions,
                agent_backend="pi",
                cwd="/x",
                after_ts=0.0,
                preexisting=set(),
                exclude_paths={other},
                timeout_s=0.0,
            )
            self.assertEqual(found, ("want", want))

    def test_find_new_pi_session_log_requires_unique_match(self) -> None:
        with TemporaryDirectory() as td:
            sessions = Path(td)
            root = sessions / "--pi-work--"
            root.mkdir(parents=True)
            _write_jsonl(root / "a.jsonl", [_header("a")])
            _write_jsonl(root / "b.jsonl", [_header("b")])
            found = find_new_session_log(
                sessions_dir=sessions,
                agent_backend="pi",
                cwd="/x",
                after_ts=0.0,
                preexisting=set(),
                timeout_s=0.0,
            )
            self.assertIsNone(found)


if __name__ == "__main__":
    unittest.main()
