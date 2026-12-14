import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import uuid

from codoxear.oar_host import Host
from test_oar_e2e import call, rows

ROOT = Path(__file__).resolve().parents[1]


class HostSocketTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "app-tests"
        scratch.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.app = Path(self.temp.name)
        self.session_id = "host-test"
        self.proc = None
        self.log = None

    def tearDown(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.log:
            self.log.close()
        self.temp.cleanup()

    @property
    def sock(self):
        return self.app / "socks" / f"{self.session_id}.sock"

    @property
    def transcript(self):
        return self.app / "sessions/oar" / f"{self.session_id}.jsonl"

    def start(self, mode="normal", command=None, extra=(), runtime="antigravity"):
        if command is None:
            command = [sys.executable, str(ROOT / "tests/mock_bridge.py"), mode, str(self.app / "commands.jsonl")]
        if self.log:
            self.log.close()
        self.log = (self.app / "host.stderr.log").open("w")
        bootstrap = f"from codoxear.oar_host import main; raise SystemExit(main(bridge_command={command!r}))"
        self.proc = subprocess.Popen([sys.executable, "-c", bootstrap, "--session-id", self.session_id,
                                      "--runtime", runtime, "--cwd", str(ROOT), "--app-dir", str(self.app), *extra],
                                     cwd=ROOT, stdout=self.log, stderr=self.log)

    def wait_state(self, predicate=lambda value: value["ready"]):
        deadline = time.monotonic() + 5
        last = None
        while time.monotonic() < deadline:
            if self.sock.exists():
                try:
                    last = call(self.sock, {"cmd": "state"}, timeout=2)
                    self.assertNotIn("send_verdict", last)
                    if predicate(last):
                        return last
                except (FileNotFoundError, ConnectionRefusedError):
                    pass
            if self.proc.poll() is not None:
                break
            time.sleep(0.01)
        self.fail(f"state never reached: {last}; stderr={(self.app / 'host.stderr.log').read_text()}")

    def shutdown(self):
        self.assertEqual(call(self.sock, {"cmd": "shutdown"}), {"ok": True})
        self.assertEqual(self.proc.wait(timeout=5), 0)
        self.assertFalse(self.sock.exists())
        self.assertEqual(json.loads(self.sock.with_suffix(".json").read_text())["state"], "DISPOSED")

    def error_shutdown(self):
        """Drain ERROR state: the host lingers after a bridge failure until shutdown."""
        # Wait for ERROR state to be visible via the socket.
        state = self.wait_state(lambda v: v.get("state") == "ERROR")
        self.assertEqual(state["state"], "ERROR")
        self.assertFalse(state["busy"])
        # The oar_session_end row was written by finish() before this call.
        # Trigger clean exit (exit code 1 because self.error is set).
        self.assertEqual(call(self.sock, {"cmd": "shutdown"}), {"ok": True})
        self.assertEqual(self.proc.wait(timeout=5), 1)
        self.assertFalse(self.sock.exists())

    def test_complete_socket_lifecycle_and_transcript(self):
        self.start(extra=["--resume", "resume-native", "--model", "chosen", "--effort", "high"])
        state = self.wait_state()
        self.assertEqual({k: state[k] for k in ("busy", "queue_len", "token", "interrupted_idle")},
                         {"busy": False, "queue_len": 0, "token": None, "interrupted_idle": False})
        self.assertFalse(state["capabilities"]["send_verdict_arms"])
        accepted = call(self.sock, {"cmd": "send", "text": "Run echo oar-e2e-ok"})
        self.assertEqual(set(accepted), {"ok", "queued", "queue_len", "outcome", "seq", "requestId"})
        self.assertEqual(accepted["outcome"], "accepted")
        self.assertIs(accepted["ok"], True)
        self.assertFalse(accepted["queued"])
        self.wait_state(lambda value: value["busy"])
        rejected = call(self.sock, {"cmd": "send", "text": "second"})
        self.assertEqual(rejected["outcome"], "rejected")
        self.assertEqual(rejected["code"], "busy")
        self.assertIn("error", rejected)
        self.assertTrue(call(self.sock, {"cmd": "state"})["busy"])
        idle = self.wait_state(lambda value: value["state"] == "IDLE")
        self.assertEqual(idle["token"], {"input": 100, "output": 20, "cacheRead": 30, "reasoning": 4})
        self.assertEqual(call(self.sock, {"cmd": "tail"}), {"tail": ""})
        for command in ("keys", "settings"):
            self.assertEqual(call(self.sock, {"cmd": command}), {"error": "unsupported"})
        self.assertEqual(call(self.sock, {"cmd": "name"}), {"error": "name required"})
        self.assertEqual(call(self.sock, {"cmd": "bogus"}), {"error": "unknown cmd"})
        self.assertEqual(call(self.sock, []), {"error": "invalid request"})
        self.assertEqual(call(self.sock, {"cmd": "send", "text": "  "}), {"error": "text required"})
        self.shutdown()
        observed = rows(self.transcript)
        self.assertEqual(observed[0]["type"], "oar_session_open")
        self.assertEqual(observed[0]["sessionId"], "resume-native")
        events = [row for row in observed if row["type"] == "oar_event"]
        for event in events:
            self.assertEqual(set(event), {"type", "ts", "seq", "agentPath", "body"})
        self.assertEqual(sum(row["type"] == "oar_usage" for row in observed), 1)
        by_kind = {row["body"]["kind"]: row["body"] for row in events}
        self.assertEqual(by_kind["tool_call_started"]["callId"], by_kind["tool_call_ended"]["callId"])
        self.assertIn("oar-e2e-ok", by_kind["text_delta"]["text"])
        commands = rows(self.app / "commands.jsonl")
        self.assertEqual(commands[0], {"t": "open", "runtime": "antigravity", "cwd": str(ROOT),
                                      "sessionId": "resume-native", "options": {"model": "chosen", "effort": "high"}})
        prompts = [command for command in commands if command["t"] == "prompt"]
        self.assertEqual(len({command["inputId"] for command in prompts}), 2)
        self.assertIn("mock bridge diagnostic", (self.app / "host.stderr.log").read_text())
        self.assertNotIn("mock bridge diagnostic", self.transcript.read_text())

    def test_non_antigravity_runtime_survives_socket_sidecar_and_transcript(self):
        self.start(runtime="claude")
        self.wait_state()
        meta = json.loads(self.sock.with_suffix(".json").read_text())
        self.assertEqual(meta["oar_runtime"], "claude")
        self.assertEqual(rows(self.transcript)[0]["runtime"], "claude")
        self.assertEqual(rows(self.app / "commands.jsonl")[0]["runtime"], "claude")
        self.assertIs(call(self.sock, {"cmd": "send", "text": "hello claude"})["ok"], True)
        self.wait_state(lambda value: value["state"] == "IDLE")
        self.shutdown()

    def test_send_during_startup_waits_for_bridge_and_dispatches_once(self):
        self.start(mode="slow")
        self.wait_state(lambda value: value["state"] == "STARTING")
        accepted = call(self.sock, {"cmd": "send", "text": "early prompt"})
        self.assertIs(accepted["ok"], True)
        self.assertEqual(accepted["outcome"], "accepted")
        self.wait_state(lambda value: value["state"] == "IDLE")
        prompts = [cmd for cmd in rows(self.app / "commands.jsonl") if cmd["t"] == "prompt"]
        self.assertEqual([cmd["text"] for cmd in prompts], ["early prompt"])
        self.shutdown()

    def test_send_during_startup_wakes_on_open_failure(self):
        self.start(mode="slow-auth")
        self.wait_state(lambda value: value["state"] == "STARTING")
        before = time.monotonic()
        response = call(self.sock, {"cmd": "send", "text": "early prompt"})
        self.assertEqual(response, {"error": "Authentication required"})
        self.assertLess(time.monotonic() - before, 3)
        self.assertFalse(any(cmd["t"] == "prompt" for cmd in rows(self.app / "commands.jsonl")))
        self.error_shutdown()

    def test_resume_appends_to_existing_log_with_history_and_context_intact(self):
        from codoxear.agent_backend import get_agent_backend
        from codoxear.rollout_chat_events import _single_chat_event
        from codoxear.rollout_tokens import _extract_token_observation

        old_log = self.app / "sessions/oar/previous.jsonl"
        old_log.parent.mkdir(parents=True)
        prior = [
            {"type": "oar_session_open", "sessionId": "native", "cwd": str(ROOT)},
            {"type": "oar_event", "seq": 1, "body": {"kind": "turn_started", "input": "remember this"}},
            {"type": "oar_event", "seq": 2, "body": {"kind": "text_delta", "text": "remembered"}},
            {"type": "oar_event", "seq": 3, "body": {"kind": "usage", "usage": {"context": {"tokens": 1234, "contextWindow": 8192}}}},
        ]
        old_log.write_text("".join(json.dumps(row) + "\n" for row in prior))
        original = old_log.read_bytes()
        self.start(extra=["--resume", "native", "--log-path", str(old_log)])
        self.wait_state()
        self.shutdown()
        self.assertTrue(old_log.read_bytes().startswith(original))
        observed = rows(old_log)
        self.assertEqual(sum(r["type"] == "oar_session_open" for r in observed), 2)
        self.assertEqual(get_agent_backend("oar").read_session_header(old_log, read_default=lambda: None)["id"], "native")
        self.assertEqual([ev["text"] for r in observed if (ev := _single_chat_event(r))], ["remember this", "remembered"])
        self.assertEqual(_extract_token_observation(observed).public_token["tokens_in_context"], 1234)
        self.assertEqual(list(old_log.parent.glob("*.jsonl")), [old_log])
        meta = json.loads(self.sock.with_suffix(".json").read_text())
        self.assertEqual(meta["log_path"], str(old_log))

    def test_repeated_resume_keeps_unique_message_ids_and_deletes_the_single_log(self):
        import threading
        from codoxear.rollout_chat_events import _single_chat_event
        from codoxear.session_lifecycle import SessionLifecycleCoordinator
        from codoxear.session_model import Session

        transcript = self.transcript
        highest_seq = -1
        native_controls = []
        for attempt in range(3):
            self.session_id = "host-test" if attempt == 0 else f"resume-{attempt}"
            extra = [] if attempt == 0 else ["--resume", "mock-native-id", "--log-path", str(transcript)]
            self.start(extra=extra)
            self.wait_state()
            native_controls.append(call(self.sock, {"cmd": "send", "text": f"turn {attempt}"})["seq"])
            self.wait_state(lambda value: value["state"] == "IDLE")
            self.shutdown()
            observed = rows(transcript)
            # This opening's events and synthetic usage all follow the old maximum.
            open_index = max(i for i, row in enumerate(observed) if row["type"] == "oar_session_open")
            new_seqs = [row["seq"] for row in observed[open_index:] if "seq" in row]
            self.assertGreater(min(new_seqs), highest_seq)
            highest_seq = max(new_seqs)
        self.assertEqual(native_controls, [1, 1, 1])  # Wire replies remain native, not offset.
        events = [ev for row in rows(transcript) if (ev := _single_chat_event(row))]
        ids = [ev["message_id"] for ev in events]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual([ev["text"] for ev in events if ev["role"] == "user"], ["turn 0", "turn 1", "turn 2"])
        self.assertEqual(len([ev for ev in events if ev["role"] == "assistant"]), 3)
        self.assertEqual(list(transcript.parent.glob("*.jsonl")), [transcript])

        session = Session(session_id=self.session_id, thread_id="mock-native-id", agent_backend="oar",
                          broker_pid=self.proc.pid, codex_pid=0, owned=True, start_ts=0, cwd=str(ROOT),
                          log_path=transcript, sock_path=self.sock)
        sessions = {self.session_id: session}
        lifecycle = SessionLifecycleCoordinator(lock=threading.Lock(), sessions=lambda: sessions,
            sock_call=lambda *args, **kwargs: {"ok": True}, process_group_alive=lambda pid: False,
            pid_alive=lambda pid: False, terminate_process_group=lambda *a, **kw: True,
            terminate_process=lambda *a, **kw: True, unlink_quiet=lambda path: path.unlink(missing_ok=True),
            commit_unknown_sends=lambda: {}, queue_has_recovery_items_locked=lambda sid: False,
            clear_deleted_session_state=lambda *a, **kw: None, read_launch_attempts=lambda: [],
            launch_attempt_row=lambda row: None, hide_session=lambda sid: None)
        self.assertTrue(lifecycle.delete_session(self.session_id))
        self.assertEqual(list(transcript.parent.glob("*.jsonl")), [])
        self.assertEqual(sessions, {})

    def test_rejection_restores_optimistic_idle_without_status_update(self):
        self.start(); self.wait_state()
        response = call(self.sock, {"cmd": "send", "text": "reject"})
        self.assertEqual(response["outcome"], "rejected")
        state = call(self.sock, {"cmd": "state"})
        self.assertEqual(state["state"], "IDLE")
        self.assertFalse(state["busy"])
        self.shutdown()

    def test_unexpected_bridge_crash_is_terminal_and_unblocks_send(self):
        self.start(); self.wait_state()
        response = call(self.sock, {"cmd": "send", "text": "crash"})
        self.assertIn("error", response)
        self.assertTrue(response["commit_unknown"])
        # Host lingers in ERROR state until shutdown; ask for it then wait for exit.
        self.error_shutdown()
        sidecar = json.loads(self.sock.with_suffix(".json").read_text())
        self.assertEqual(sidecar["state"], "ERROR")
        self.assertIn("code 7", sidecar["error"])
        observed = rows(self.transcript)
        self.assertEqual(observed[-1]["reason"], "bridge_crash")
        self.assertEqual(observed[-1]["code"], 7)
        self.assertEqual(observed[-2]["type"], "oar_error")

    def test_open_auth_error_is_visible_before_exit_and_in_sidecar(self):
        self.start(mode="auth")
        # error_shutdown verifies ERROR state visibility, triggers shutdown, then waits.
        self.error_shutdown()
        observed = rows(self.transcript)
        self.assertEqual(observed[0]["code"], "auth_error")
        self.assertEqual(observed[-1]["type"], "oar_session_end")
        self.assertEqual(json.loads(self.sock.with_suffix(".json").read_text())["error"], "Authentication required")

    def test_malformed_bridge_output_is_terminal(self):
        self.start(); self.wait_state()
        response = call(self.sock, {"cmd": "send", "text": "garbage"})
        self.assertIn("error", response)
        # Host lingers in ERROR state; shut it down before asserting.
        self.error_shutdown()
        self.assertEqual(json.loads(self.sock.with_suffix(".json").read_text())["state"], "ERROR")

    def test_spawn_failure_has_error_and_end_rows(self):
        self.start(command=[str(self.app / "nonexistent-node")])
        # Spawn failures never reach the read_bridge thread, so finish() is called
        # from run() directly with dispose_requested=False and an error set.
        self.error_shutdown()
        observed = rows(self.transcript)
        self.assertEqual([row["type"] for row in observed], ["oar_error", "oar_session_end"])
        self.assertEqual(observed[0]["code"], "spawn_failed")

    def test_sigterm_disposes_bridge_and_writes_end(self):
        self.start(); self.wait_state()
        self.proc.send_signal(signal.SIGTERM)
        self.assertEqual(self.proc.wait(timeout=5), 0)
        self.assertEqual(rows(self.transcript)[-1]["reason"], "disposed")
        self.assertEqual(rows(self.app / "commands.jsonl")[-1], {"t": "dispose"})

    def test_keys_interrupt_dispatches_abort_and_bare_keys_stays_unsupported(self):
        self.start(); self.wait_state()
        self.assertEqual(call(self.sock, {"cmd": "keys"}), {"error": "unsupported"})
        self.assertEqual(call(self.sock, {"cmd": "keys", "seq": "\\x1b"}), {"error": "unsupported"})
        idle_abort = call(self.sock, {"cmd": "keys", "seq": "\\x1b", "interrupt": True})
        self.assertIn("error", idle_abort)
        self.assertEqual(idle_abort.get("code"), "no_active_turn")
        self.assertEqual(call(self.sock, {"cmd": "state"})["state"], "IDLE")

        accepted = call(self.sock, {"cmd": "send", "text": "hold"})
        self.assertEqual(accepted["outcome"], "accepted")
        self.wait_state(lambda value: value["busy"])
        aborted = call(self.sock, {"cmd": "keys", "seq": "\\x1b", "interrupt": True})
        self.assertTrue(aborted.get("ok"))
        self.assertEqual(aborted.get("outcome"), "accepted")
        self.wait_state(lambda value: value["state"] == "IDLE")
        commands = rows(self.app / "commands.jsonl")
        self.assertEqual(sum(cmd["t"] == "abort" for cmd in commands), 2)
        self.shutdown()

    def test_real_two_process_pipeline_with_in_process_mock_runtime(self):
        # Both production processes run unchanged; only OAR's runtime import is replaced.
        self.session_id = "mock-pipeline-" + uuid.uuid4().hex[:8]
        command = ["node", "--experimental-loader", str(ROOT / "tests/mock_oar_loader.mjs"), str(ROOT / "codoxear/oar_bridge/oar-bridge.mjs")]
        self.start(command=command)
        initial = self.wait_state()
        response = call(self.sock, {"cmd": "send", "text": "Run echo oar-e2e-ok"})
        self.assertEqual(response["outcome"], "accepted")
        running = self.wait_state(lambda value: value["busy"])
        idle = self.wait_state(lambda value: value["state"] == "IDLE")
        self.shutdown()
        observed = rows(self.transcript)
        events = {row["body"]["kind"]: row["body"] for row in observed if row["type"] == "oar_event"}
        self.assertIn("turn_started", events)
        self.assertEqual(events["tool_call_started"]["callId"], events["tool_call_ended"]["callId"])
        self.assertIn("oar-e2e-ok", events["text_delta"]["text"])
        self.assertEqual(events["turn_ended"]["outcome"]["kind"], "completed")
        self.assertEqual(sum(row["type"] == "oar_usage" for row in observed), 1)
        self.assertEqual(observed[-1]["type"], "oar_session_end")
        (self.app / "latest-pipeline.json").write_text(json.dumps({"result": "PASS (mock runtime)",
            "transcript": str(self.transcript), "initial": initial, "running": running, "idle": idle,
            "send": response}, indent=2) + "\n")


class HostStateAndDurabilityTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "app-tests").mkdir(exist_ok=True)

    def make_host(self, directory):
        args = argparse.Namespace(app_dir=Path(directory), session_id="unit", runtime="antigravity", cwd=ROOT,
                                  resume=None, model=None, effort=None, log_path=None)
        host = Host(args)
        self.addCleanup(host.transcript.close)
        return host

    def test_state_machine_and_each_row_fsynced(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "app-tests") as directory:
            host = self.make_host(directory)
            self.assertEqual(host.state, "STARTING")
            descriptor = host.transcript.fileno()
            synced = []
            real_fsync = os.fsync
            def track_fsync(fd):
                if fd == descriptor:
                    synced.append(Path(host.log_path).read_text().splitlines()[-1])
                real_fsync(fd)
            with patch("codoxear.oar_host.os.fsync", side_effect=track_fsync):
                host.handle_wire({"t": "ready", "sessionId": "native", "capabilities": {}, "refusedOptions": {}})
                self.assertEqual(host.state, "OPEN")
                host.handle_wire({"t": "status", "seq": 1, "status": {"kind": "idle"}})
                self.assertEqual(host.state, "IDLE")
                host.handle_wire({"t": "status", "seq": 2, "status": {"kind": "running"}})
                self.assertEqual(host.state, "RUNNING")
                host.handle_wire({"t": "event", "seq": 3, "agentPath": ["child"], "body": {"kind": "text_delta", "text": "世界"}})
                host.handle_wire({"t": "usage", "seq": 4, "total": {"input": 10, "output": 3}})
                host.handle_wire({"t": "usage", "seq": 5, "total": {"input": 10, "output": 3}})
                host.handle_wire({"t": "status", "seq": 6, "status": {"kind": "idle"}})
                host.dispose_requested = True
                host.finish(0)
                host.finish(0)  # Ending is idempotent.
                self.assertEqual(host.state, "DISPOSED")
            self.assertEqual([json.loads(line)["type"] for line in synced],
                             ["oar_session_open", "oar_event", "oar_usage", "oar_session_end"])
            self.assertEqual(len(rows(host.log_path)), len(synced))
            self.assertNotIn("send_verdict", host.state_handler({})[0])

    def test_startup_send_timeout_and_terminal_states_are_not_dispatched(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "app-tests") as directory:
            host = self.make_host(directory)
            with patch.object(host.ready_event, "wait", return_value=False) as wait, patch.object(host, "send_wire") as send:
                self.assertEqual(host.send_handler({"text": "early"})[0], {"error": "session not ready"})
                wait.assert_called_once_with(15.0)
                send.assert_not_called()
            host.finish(0)
            self.assertTrue(host.ready_event.is_set())
            self.assertEqual(host.send_handler({"text": "late"})[0], {"error": "session not ready"})

    def test_terminal_error_cannot_be_overwritten_by_late_status(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "app-tests") as directory:
            host = self.make_host(directory)
            host.fail("lost bridge")
            host.handle_wire({"t": "status", "seq": 9, "status": {"kind": "idle"}})
            host.finish(0)
            self.assertEqual(host.state, "ERROR")
            self.assertEqual(host.returncode, 1)
            self.assertEqual(rows(host.log_path)[-1]["reason"], "bridge_crash")

    def test_usage_context_event_updates_token_snapshot_and_ignores_subagent(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "app-tests") as directory:
            host = self.make_host(directory)
            host.handle_wire({
                "t": "event",
                "seq": 10,
                "agentPath": ["child"],
                "body": {"kind": "usage", "usage": {"context": {"tokens": 99999, "contextWindow": 1048576}}},
            })
            self.assertIsNone(host.state_handler({})[0]["token"])
            host.handle_wire({
                "t": "event",
                "seq": 11,
                "agentPath": [],
                "body": {"kind": "usage", "usage": {"context": {"tokens": 16164, "contextWindow": 1048576, "percent": 2}}},
            })
            token = host.state_handler({})[0]["token"]
            self.assertEqual(token["tokens_in_context"], 16164)
            self.assertEqual(token["context_window"], 1048576)
            self.assertIsInstance(token["percent_remaining"], int)
            self.assertIsInstance(token["tokens_remaining"], int)

    @unittest.skipUnless(sys.platform == "linux", "Linux parent-death signal")
    def test_bridge_dies_with_sigterm_when_host_is_hard_killed(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "app-tests") as directory:
            result = subprocess.run([sys.executable, str(ROOT / "tests/oar_parent_death_probe.py"), directory],
                                    cwd=ROOT, capture_output=True, text=True, timeout=12)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("bridge received parent-death SIGTERM and was reaped", result.stdout)

    def test_linux_child_setup_handles_missing_prctl_and_parent_race(self):
        from codoxear.oar_host import _bridge_child_setup
        with patch("codoxear.oar_host.os.setsid") as setsid, patch("codoxear.oar_host.ctypes.CDLL", side_effect=OSError), \
                patch("codoxear.oar_host.os.getppid", return_value=42), patch("codoxear.oar_host.os.kill") as kill:
            _bridge_child_setup(42)
            setsid.assert_called_once_with()
            kill.assert_not_called()
        with patch("codoxear.oar_host.os.setsid"), patch("codoxear.oar_host.ctypes.CDLL") as libc, \
                patch("codoxear.oar_host.os.getppid", return_value=1), patch("codoxear.oar_host.os.getpid", return_value=99), \
                patch("codoxear.oar_host.os.kill") as kill:
            _bridge_child_setup(42)
            libc.return_value.prctl.assert_called_once_with(1, signal.SIGTERM)
            kill.assert_called_once_with(99, signal.SIGTERM)

    def test_model_and_effort_write_oar_settings_rows(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "app-tests") as directory:
            host = self.make_host(directory)
            host.handle_wire({"t": "model", "seq": 1, "model": "gemini-3-pro"})
            host.handle_wire({"t": "effort", "seq": 2, "effort": "high"})
            settings_rows = [r for r in rows(host.log_path) if r["type"] == "oar_settings"]
            self.assertEqual(len(settings_rows), 2)
            self.assertEqual((settings_rows[0]["model"], settings_rows[0]["effort"]), ("gemini-3-pro", None))
            self.assertEqual((settings_rows[1]["model"], settings_rows[1]["effort"]), ("gemini-3-pro", "high"))


if __name__ == "__main__":
    unittest.main(verbosity=2)


def test_discovery_and_send_use_real_host_control(tmp_path):
    """The server discovers an actual host sidecar and sends through its socket."""
    from codoxear import server
    from codoxear.session_discovery import discover_sessions
    from codoxear.session_input import parse_confirmed_send_response
    from codoxear.rollout_chat_events import _single_chat_event

    sock = tmp_path / "socks" / "discovery.sock"
    command = [sys.executable, str(ROOT / "tests/mock_bridge.py"), "normal", str(tmp_path / "commands")]
    bootstrap = f"from codoxear.oar_host import main; raise SystemExit(main(bridge_command={command!r}))"
    proc = subprocess.Popen([sys.executable, "-c", bootstrap, "--session-id", "discovery", "--runtime", "antigravity",
                             "--cwd", str(ROOT), "--app-dir", str(tmp_path)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if sock.exists():
                try:
                    state = call(sock, {"cmd": "state"})
                    if state.get("ready") and state.get("model") == "mock-model" and state.get("effort") == "high":
                        break
                except (OSError, AssertionError):
                    pass
            time.sleep(.01)
        else:
            raise AssertionError("mock host did not become ready")
        result = discover_sessions(tmp_path / "socks", proc_root=Path("/proc"), hidden_sessions=set(), deps=server.MANAGER._discovery_deps())
        assert len(result.registrations) == 1
        reg = result.registrations[0]
        assert (reg.agent_backend, reg.thread_id, reg.sync_send_supported) == ("oar", "mock-native-id", True)
        assert reg.model == "mock-model" and reg.reasoning_effort == "high"
        response = server._call_control_socket_impl(sock, {"cmd": "send", "sync": True, "text": "hello"}, timeout_s=5)
        parsed = parse_confirmed_send_response(response, raise_commit_unknown=lambda msg: (_ for _ in ()).throw(AssertionError(msg)), injection_error=ValueError)
        assert parsed.queue_len == 0 and response["outcome"] == "accepted"
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            events = [_single_chat_event(row) for row in rows(reg.log_path)]
            if any(event and event.get("text") == "mock stdout: oar-e2e-ok" for event in events):
                break
            time.sleep(.01)
        else:
            raise AssertionError("assistant reply not projected")
    finally:
        if proc.poll() is None:
            try:
                call(sock, {"cmd": "shutdown"})
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait()
