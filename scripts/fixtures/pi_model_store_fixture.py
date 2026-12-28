#!/usr/bin/env python3
"""Disposable Pi profile, controlled store edit, and transparent CLI tracing."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

PROVIDER = "store-fixture"
A, B, ANCHOR = "discovered-a", "discovered-b", "fixture-anchor"
WORKSPACE = "/home/tester/model-store-workspace"
AGENT = Path("/home/tester/.pi/agent")
STORE = AGENT / "models-store.json"
TRACE = Path("/tmp/model-store-pi.jsonl")


def model(model_id, window, levels):
    return dict(id=model_id, name=model_id, provider=PROVIDER, api="openai-completions",
                baseUrl="http://127.0.0.1:1", input=["text"], reasoning=True,
                cost=dict(input=0, output=0, cacheRead=0, cacheWrite=0),
                contextWindow=window, maxTokens=8192, thinkingLevelMap=levels)


def store(revision):
    anchor = model(ANCHOR, 48000, {})
    if revision == "A":
        dynamic = model(A, 64000, {"high": None, "xhigh": "xhigh"})
    else:
        dynamic = model(B, 96000, {"low": None, "max": "max"})
    return json.dumps({PROVIDER: {"models": [anchor, dynamic]}}, separators=(",", ":")).encode()


def signature(path):
    if not path.is_file():
        return None
    data = path.read_bytes()
    return dict(size=len(data), mtime_ns=path.stat().st_mtime_ns,
                sha256=hashlib.sha256(data).hexdigest())


def status():
    inputs = ["models.json", "auth.json", "settings.json", "provider-fallback.json", "self-update.json"]
    inputs += [str(path.relative_to(AGENT)) for path in sorted((AGENT / "extensions").rglob("*"))]
    return dict(store=signature(STORE), config={name: signature(AGENT / name) for name in inputs},
                trace=[json.loads(line) for line in TRACE.read_text().splitlines()] if TRACE.exists() else [])


def main():
    if Path(sys.argv[0]).name == "pi-instrumented":
        args = sys.argv[1:]
        ppid = os.getppid()
        parent = Path(f"/proc/{ppid}/cmdline").read_bytes().decode().strip("\0").split("\0")
        with TRACE.open("a") as stream:
            stream.write(json.dumps(dict(event="cli", pid=os.getpid(), ppid=ppid, parent=parent,
                                         args=args, offline=os.environ.get("PI_OFFLINE"))) + "\n")
        os.execv("/usr/local/bin/pi", ["pi", *args])
    action = sys.argv[1]
    if action == "init":
        (AGENT / "extensions").mkdir(parents=True)
        Path(WORKSPACE).mkdir()
        shutil.copyfile(Path(__file__).with_name("pi_model_store_provider.ts"), AGENT / "extensions/provider.ts")
        (AGENT / "models.json").write_text('{"providers":{}}\n')
        (AGENT / "auth.json").write_text('{}\n')
        (AGENT / "settings.json").write_text(json.dumps(dict(defaultProvider=PROVIDER,
            defaultModel=ANCHOR, defaultThinkingLevel="medium", defaultProjectTrust="always")))
        # Trailing JSON whitespace equalizes size without changing store values.
        STORE.write_bytes(store("A").ljust(max(len(store("A")), len(store("B")))) + b"\n")
    elif action == "publish-b":
        initial = STORE.stat()
        assert json.loads(STORE.read_bytes()) == json.loads(store("A"))
        replacement = STORE.with_suffix(".new")
        replacement.write_bytes(store("B").ljust(initial.st_size - 1) + b"\n")
        os.utime(replacement, ns=(initial.st_atime_ns, max(initial.st_mtime_ns + 1, time.time_ns())))
        replacement.replace(STORE)
        assert STORE.stat().st_size == initial.st_size
    elif action != "status":
        raise SystemExit(f"unknown fixture action: {action}")
    print(json.dumps(status()))


if __name__ == "__main__":
    main()
