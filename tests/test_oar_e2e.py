#!/usr/bin/env python3
"""Real agy end-to-end acceptance; no runtime stubs and no login flow."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from codoxear.rollout_chat_events import _single_chat_event
from codoxear.rollout_tokens import _extract_token_observation

APP = ROOT / "app"
PROMPT = "Run `echo oar-e2e-ok` with your shell tool and tell me the exact stdout."


def call(sock_path, request, timeout=15):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(str(sock_path))
        client.sendall((json.dumps(request) + "\n").encode())
        with client.makefile("rb") as stream:
            line = stream.readline()
            assert line, "empty socket response"
            return json.loads(line)


def rows(path):
    if not path.exists():
        return []
    # Ignore only a currently incomplete trailing row; malformed complete rows fail.
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="explicitly enable the real agy test after login is restored")
    if not parser.parse_args().live:
        print("SKIP: agy login required (DEFERRED-AUTH); rerun with --live after authentication is restored")
        return 0
    APP.mkdir(parents=True, exist_ok=True)
    session_id = "e2e-" + uuid.uuid4().hex[:12]
    sock = APP / "socks" / f"{session_id}.sock"
    transcript = APP / "sessions" / "oar" / f"{session_id}.jsonl"
    log_path = APP / f"{session_id}.stderr.log"
    evidence = {"session_id": session_id, "transcript": str(transcript), "stderr": str(log_path), "states": []}
    deadline = time.monotonic() + 120
    with log_path.open("w") as log:
        proc = subprocess.Popen([sys.executable, str(ROOT.parent / "codoxear/oar_host.py"), "--session-id", session_id,
                                 "--runtime", "antigravity", "--cwd", str(ROOT), "--app-dir", str(APP)],
                                stdout=log, stderr=log, start_new_session=True)
        try:
            while time.monotonic() < deadline:
                assert proc.poll() is None, f"host exited during startup: {log_path.read_text()}"
                if sock.exists():
                    state = call(sock, {"cmd": "state"})
                    assert "send_verdict" not in state
                    assert state["queue_len"] == 0 and state["interrupted_idle"] is False
                    assert not state.get("error"), state
                    if state["ready"]:
                        assert state["state"] == "IDLE" and not state["busy"], state
                        assert state["capabilities"]["send_verdict_arms"] is False
                        evidence["states"].append(state)
                        break
                time.sleep(0.1)
            else:
                raise AssertionError("120s deadline reached while opening")
            evidence["send"] = call(sock, {"cmd": "send", "text": PROMPT})
            assert evidence["send"]["outcome"] == "accepted", evidence["send"]
            assert "error" not in evidence["send"]
            saw_busy = False
            while time.monotonic() < deadline:
                assert proc.poll() is None, f"host exited during turn: {log_path.read_text()}"
                state = call(sock, {"cmd": "state"})
                assert "send_verdict" not in state
                assert not state.get("error"), state
                if not evidence["states"] or state != evidence["states"][-1]:
                    evidence["states"].append(state)
                saw_busy |= state["busy"]
                if saw_busy and not state["busy"]:
                    assert state["state"] == "IDLE"
                    break
                time.sleep(0.1)
            else:
                raise AssertionError("120s deadline reached waiting for busy→idle")
            observed = rows(transcript)
            events = [row for row in observed if row["type"] == "oar_event"]
            user_events = [ev for row in events if row["body"]["kind"] == "turn_started"
                           for ev in (_single_chat_event(row),) if ev is not None]
            assert any(ev.get("role") == "user" and ev.get("text") == PROMPT for ev in user_events), (
                f"turn_started did not project user prompt: {user_events}"
            )
            text = "".join(row["body"]["text"] for row in events if row["body"]["kind"] == "text_delta")
            assert text, "no text_delta"
            assert "oar-e2e-ok" in text, f"assistant did not report exact stdout: {text}"
            started = {(tuple(row["agentPath"]), row["body"]["callId"]): row for row in events
                       if row["body"]["kind"] == "tool_call_started"}
            ended = {(tuple(row["agentPath"]), row["body"]["callId"]): row for row in events
                     if row["body"]["kind"] == "tool_call_ended"}
            assert started and started.keys() == ended.keys(), f"unmatched tools: {started.keys()} / {ended.keys()}"
            assert any("oar-e2e-ok" in json.dumps(row["body"]) for row in ended.values()), "tool result lacks stdout marker"
            assert any(row["body"]["kind"] == "usage" for row in events), "no native usage event"
            usage = [row for row in observed if row["type"] == "oar_usage"
                     and isinstance(row.get("total"), dict) and row["total"].get("input", 0) > 0]
            context_usage = [
                row["body"]["usage"]["context"] for row in events
                if not row.get("agentPath") and row["body"]["kind"] == "usage"
                and isinstance(row["body"].get("usage"), dict)
                and isinstance(row["body"]["usage"].get("context"), dict)
                and row["body"]["usage"]["context"].get("tokens", 0) > 0
                and row["body"]["usage"]["context"].get("contextWindow", 0) > 0
            ]
            assert usage or context_usage, "no reported token snapshot"
            token_snapshot = _extract_token_observation(observed).public_token
            assert token_snapshot is not None, "token observation returned None"
            outcomes = [row["body"]["outcome"]["kind"] for row in events if row["body"]["kind"] == "turn_ended"]
            assert outcomes[-1:] == ["completed"], f"turn did not complete: {outcomes}"
            assert call(sock, {"cmd": "tail"}) == {"tail": ""}
            for command in ("keys", "settings"):
                assert call(sock, {"cmd": command}) == {"error": "unsupported"}
            # The real bridge acknowledges set_name; the host records the held name.
            native_id = json.loads(sock.with_suffix(".json").read_text())["oar_session_id"]
            evidence["name"] = call(sock, {"cmd": "name", "name": "oar-e2e"})
            assert evidence["name"] == {"ok": True, "name": "oar-e2e", "thread_id": native_id}, evidence["name"]
            assert json.loads(sock.with_suffix(".json").read_text())["session_name"] == "oar-e2e"
            evidence["shutdown"] = call(sock, {"cmd": "shutdown"})
            assert evidence["shutdown"] == {"ok": True}
            assert proc.wait(timeout=15) == 0, f"unclean host exit: {log_path.read_text()}"
            observed = rows(transcript)
            end = [row for row in observed if row["type"] == "oar_session_end"]
            assert len(end) == 1 and end[0]["reason"] == "disposed" and end[0]["code"] == 0, end
            assert [row["name"] for row in observed if row["type"] == "oar_session_name"] == ["oar-e2e"]
            assert not sock.exists(), "stale control socket"
            sidecar = json.loads(sock.with_suffix(".json").read_text())
            assert sidecar["oar_session_id"] and sidecar["state"] == "DISPOSED", sidecar
            assert sidecar["log_path"] == str(transcript)
            evidence.update(result="PASS", row_count=len(observed),
                            usage=usage[-1]["total"] if usage else context_usage[-1],
                            token_snapshot=token_snapshot,
                            oar_session_id=sidecar["oar_session_id"])
            print(f"PASS {transcript}")
            return 0
        except Exception as exc:
            evidence.update(result="FAIL", error=str(exc))
            print(f"FAIL {transcript}: {exc}", file=sys.stderr)
            return 1
        finally:
            if proc.poll() is None:
                try:
                    call(sock, {"cmd": "shutdown"}, timeout=2)
                except (OSError, AssertionError):
                    proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            (APP / "latest-e2e.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
