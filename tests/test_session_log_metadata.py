from pathlib import Path
from unittest.mock import patch

import pytest

from codoxear.agent_backend import get_agent_backend
from codoxear.session_log_metadata import infer_session_meta_backend, sessions_dir_for_backend


@pytest.mark.parametrize("backend", ["codex", "pi", "cc", "oar"])
def test_sessions_root_and_metadata_inference_use_supplied_roots(tmp_path, backend):
    roots = {name: tmp_path / name for name in ("codex", "pi", "cc", "oar")}
    assert sessions_dir_for_backend(backend, **{f"{name}_sessions_dir": root for name, root in roots.items()}) == roots[backend]
    assert infer_session_meta_backend(roots[backend] / "session.jsonl", pi_sessions_dir=roots["pi"],
                                     cc_sessions_dir=roots["cc"], oar_sessions_dir=roots["oar"]) == backend


def test_oar_resume_candidates_http_uses_configured_app_dir(tmp_path, monkeypatch):
    import http.server
    import json
    import threading
    from urllib.parse import urlencode
    from urllib.request import Request, urlopen
    from codoxear import server
    from codoxear.auth import sign_cookie
    from codoxear.server_handler import make_server_handler

    root = tmp_path / "app/sessions/oar"
    root.mkdir(parents=True)
    log = root / "saved.jsonl"
    log.write_text(json.dumps({"type": "oar_session_open", "sessionId": "native", "cwd": str(tmp_path)}) + "\n")
    secret = b"oar-resume-http-test"
    monkeypatch.setattr(server, "APP_DIR", tmp_path / "app")
    monkeypatch.setattr(server, "HMAC_SECRET", secret)
    instance = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_server_handler(server))
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    try:
        query = urlencode({"cwd": str(tmp_path), "agent_backend": "oar"})
        req = Request(f"http://127.0.0.1:{instance.server_port}/api/session_resume_candidates?{query}",
                      headers={"Cookie": f"{server.COOKIE_NAME}={sign_cookie({'v': 1}, secret=secret)}"})
        with urlopen(req, timeout=3) as response:
            assert response.status == 200
            body = json.load(response)
        assert [(row["session_id"], row["log_path"]) for row in body["sessions"]] == [("native", str(log))]
    finally:
        instance.shutdown()
        instance.server_close()
        thread.join(timeout=3)


def test_oar_root_defaults_to_adapter_and_does_not_capture_an_override(tmp_path):
    backend = get_agent_backend("oar")
    with patch.object(type(backend), "sessions_dir", return_value=tmp_path / "default"):
        assert sessions_dir_for_backend("oar", codex_sessions_dir=Path("codex"), pi_sessions_dir=Path("pi"),
                                        cc_sessions_dir=Path("cc")) == tmp_path / "default"
        assert infer_session_meta_backend(tmp_path / "default/session.jsonl", pi_sessions_dir=Path("pi"),
                                          cc_sessions_dir=Path("cc")) == "oar"
