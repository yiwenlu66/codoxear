import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from codoxear.rollout_chat_batch import _extract_chat_events
from codoxear.rollout_idle import _analyze_log_chunk
from codoxear.server import _compute_idle_from_log


def _write_jsonl(path: Path, objs: list[dict]) -> None:
    path.write_text("".join(json.dumps(o) + "\n" for o in objs), encoding="utf-8")


class TestIdleHeuristics(unittest.TestCase):
    def test_fresh_session_is_idle(self) -> None:
        with TemporaryDirectory() as td:
            p = Path(td) / "rollout.jsonl"
            _write_jsonl(p, [{"type": "session", "id": "s"}])
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), True)













    def test_pi_error_message_without_terminal_row_stays_busy(self) -> None:
        """Pi's error row has no terminal/retry discriminator, so it cannot end a turn."""
        with TemporaryDirectory() as td:
            p = Path(td) / "pi.jsonl"
            _write_jsonl(
                p,
                [
                    {"type": "session", "id": "s", "cwd": "/tmp"},
                    {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}},
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [],
                            "stopReason": "error",
                            "errorMessage": "401 Invalid API key",
                        },
                    },
                ],
            )
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), False)

    def test_pi_error_then_retry_activity_stays_busy(self) -> None:
        with TemporaryDirectory() as td:
            p = Path(td) / "pi.jsonl"
            _write_jsonl(
                p,
                [
                    {"type": "session", "id": "s", "cwd": "/tmp"},
                    {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}},
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [],
                            "stopReason": "error",
                            "errorMessage": "429 rate limit; retrying",
                        },
                    },
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "thinking", "thinking": "retrying"}],
                            "stopReason": "toolUse",
                        },
                    },
                ],
            )
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), False)

    def test_pi_error_then_final_response_is_idle(self) -> None:
        with TemporaryDirectory() as td:
            p = Path(td) / "pi.jsonl"
            _write_jsonl(
                p,
                [
                    {"type": "session", "id": "s", "cwd": "/tmp"},
                    {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}},
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [],
                            "stopReason": "error",
                            "errorMessage": "503 overloaded; retrying",
                        },
                    },
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "done after retry"}],
                            "stopReason": "stop",
                        },
                    },
                ],
            )
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), True)

    def test_pi_length_tool_call_message_is_not_idle(self) -> None:
        with TemporaryDirectory() as td:
            p = Path(td) / "pi.jsonl"
            _write_jsonl(
                p,
                [
                    {"type": "session", "id": "s", "cwd": "/tmp"},
                    {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "run"}]}},
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": "partial"},
                                {"type": "toolCall", "id": "tool-1", "name": "bash", "arguments": {"command": "pwd"}},
                            ],
                            "stopReason": "length",
                        },
                    },
                ],
            )
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), False)

    def test_pi_length_visible_text_message_remains_busy(self) -> None:
        with TemporaryDirectory() as td:
            p = Path(td) / "pi.jsonl"
            _write_jsonl(
                p,
                [
                    {"type": "session", "id": "s", "cwd": "/tmp"},
                    {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "run"}]}},
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "partial before compaction"}],
                            "stopReason": "length",
                        },
                    },
                ],
            )
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), False)

    def test_pi_length_text_compaction_continuation_remains_busy_with_pending_tool(self) -> None:
        with TemporaryDirectory() as td:
            p = Path(td) / "pi.jsonl"
            prefix_rows = [
                {"type": "session", "id": "s", "cwd": "/tmp"},
                {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "run"}]}},
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "partial before compaction"}],
                        "stopReason": "length",
                    },
                },
            ]
            _write_jsonl(p, prefix_rows)
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), False)

            _write_jsonl(
                p,
                prefix_rows
                + [
                    {"type": "compaction", "message": "compacting context"},
                    {"type": "custom_message", "message": "continuing"},
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": "continuing with a tool"},
                                {"type": "toolCall", "id": "tool-1", "name": "bash", "arguments": {"command": "pwd"}},
                            ],
                            "stopReason": "toolUse",
                        },
                    },
                ],
            )
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), False)

    def test_pi_length_thinking_only_message_remains_busy(self) -> None:
        with TemporaryDirectory() as td:
            p = Path(td) / "pi.jsonl"
            _write_jsonl(
                p,
                [
                    {"type": "session", "id": "s", "cwd": "/tmp"},
                    {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "run"}]}},
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "thinking", "thinking": "internal before compaction"}],
                            "stopReason": "length",
                        },
                    },
                ],
            )
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), False)

    def test_pi_stop_empty_message_is_idle(self) -> None:
        with TemporaryDirectory() as td:
            p = Path(td) / "pi.jsonl"
            _write_jsonl(
                p,
                [
                    {"type": "session", "id": "s", "cwd": "/tmp"},
                    {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}},
                    {"type": "message", "message": {"role": "assistant", "content": [], "stopReason": "stop"}},
                ],
            )
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), True)

    def test_pi_end_turn_empty_message_is_idle(self) -> None:
        with TemporaryDirectory() as td:
            p = Path(td) / "pi.jsonl"
            _write_jsonl(
                p,
                [
                    {"type": "session", "id": "s", "cwd": "/tmp"},
                    {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}},
                    {"type": "message", "message": {"role": "assistant", "content": [], "stopReason": "end_turn"}},
                ],
            )
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), True)

    def test_pi_stop_thinking_only_message_is_idle(self) -> None:
        with TemporaryDirectory() as td:
            p = Path(td) / "pi.jsonl"
            _write_jsonl(
                p,
                [
                    {"type": "session", "id": "s", "cwd": "/tmp"},
                    {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}},
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "thinking", "thinking": "internal"}],
                            "stopReason": "stop",
                        },
                    },
                ],
            )
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), True)

    def test_pi_nonterminal_thinking_message_remains_busy(self) -> None:
        with TemporaryDirectory() as td:
            p = Path(td) / "pi.jsonl"
            _write_jsonl(
                p,
                [
                    {"type": "session", "id": "s", "cwd": "/tmp"},
                    {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}},
                    {"type": "message", "message": {"role": "assistant", "content": [{"type": "thinking", "thinking": "internal"}]}},
                ],
            )
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), False)

    def test_pi_tool_use_tool_call_message_remains_busy(self) -> None:
        with TemporaryDirectory() as td:
            p = Path(td) / "pi.jsonl"
            _write_jsonl(
                p,
                [
                    {"type": "session", "id": "s", "cwd": "/tmp"},
                    {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "run"}]}},
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "toolCall", "id": "tool-1", "name": "bash", "arguments": {}}],
                            "stopReason": "toolUse",
                        },
                    },
                ],
            )
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), False)

    def test_pi_aborted_message_is_idle(self) -> None:
        with TemporaryDirectory() as td:
            p = Path(td) / "pi.jsonl"
            _write_jsonl(
                p,
                [
                    {"type": "session", "id": "s", "cwd": "/tmp"},
                    {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}},
                    {"type": "message", "message": {"role": "assistant", "content": [], "stopReason": "aborted"}},
                ],
            )
            self.assertIs(_compute_idle_from_log(p, max_scan_bytes=64 * 1024), True)


if __name__ == "__main__":
    unittest.main()


class TestAnalyzeLogChunkBackendRows(unittest.TestCase):










    def test_live_meta_delta_carries_exact_pi_reasoning_tokens(self) -> None:
        _events, meta_delta, _flags, _diag = _extract_chat_events(
            [
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "thinking", "thinking": "live"}],
                        "usage": {"reasoning": 1200},
                    },
                }
            ]
        )
        self.assertEqual(meta_delta["thinking"], 1)
        self.assertEqual(meta_delta["thinking_tokens"], 1200)

    def test_compute_idle_handles_pi_tool_turn(self) -> None:
        with TemporaryDirectory() as td:
            pi_log = Path(td) / "pi.jsonl"
            rows = [
                {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "run"}]}},
                {"type": "message", "message": {"role": "assistant", "content": [{"type": "toolCall", "id": "t1", "name": "bash", "arguments": {"command": "sleep"}}]}},
            ]
            pi_log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            self.assertFalse(_compute_idle_from_log(pi_log))
