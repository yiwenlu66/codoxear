"""Docker-only Linux probe; reap the bridge adopted after killing its host."""
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

def probe(app: Path) -> None:
    # This probe, not container PID1, owns and reaps the orphan's exit status.
    assert ctypes.CDLL("libc.so.6").prctl(36, 1) == 0  # PR_SET_CHILD_SUBREAPER
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, str(root / "tests/mock_bridge.py"), "normal", str(app / "commands.jsonl")]
    bootstrap = f"from codoxear.oar_host import main; raise SystemExit(main(bridge_command={command!r}))"
    host = subprocess.Popen([sys.executable, "-c", bootstrap, "--session-id", "death-probe",
                             "--runtime", "antigravity", "--cwd", str(root), "--app-dir", str(app)])
    child = None
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            children = Path(f"/proc/{host.pid}/task/{host.pid}/children").read_text().split()
            if children and (app / "commands.jsonl").exists():
                child = int(children[0])
                break
            time.sleep(.01)
        assert child is not None, "host never spawned/opened its bridge"
        assert os.getpgid(child) == child, "bridge lost its separate process group"
        host.kill()
        host.wait(timeout=2)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            pid, status = os.waitpid(child, os.WNOHANG)
            if pid:
                child = None
                assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGTERM, status
                print("bridge received parent-death SIGTERM and was reaped")
                return
            time.sleep(.01)
        raise AssertionError("bridge survived owner death")
    finally:
        if host.poll() is None:
            host.kill()
            host.wait()
        if child is not None:
            os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)


if __name__ == "__main__":
    probe(Path(sys.argv[1]))
