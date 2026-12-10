from codoxear.rollout_tokens import _extract_token_observation


def test_oar_usage_is_cumulative_and_cache_is_not_double_counted():
    obs = _extract_token_observation([{"type": "oar_usage", "total": {"input": 100, "output": 20, "cacheRead": 30, "reasoning": 4}}])
    assert obs.public_token == {"context_tokens": 100, "total_tokens": 120, "reasoning_tokens": 4}


def test_oar_usage_requires_real_counts():
    assert not _extract_token_observation([{"type": "oar_usage", "total": {"input": True, "output": 2}}]).observed
