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


def test_oar_root_defaults_to_adapter_and_does_not_capture_an_override(tmp_path):
    backend = get_agent_backend("oar")
    with patch.object(type(backend), "sessions_dir", return_value=tmp_path / "default"):
        assert sessions_dir_for_backend("oar", codex_sessions_dir=Path("codex"), pi_sessions_dir=Path("pi"),
                                        cc_sessions_dir=Path("cc")) == tmp_path / "default"
        assert infer_session_meta_backend(tmp_path / "default/session.jsonl", pi_sessions_dir=Path("pi"),
                                          cc_sessions_dir=Path("cc")) == "oar"
