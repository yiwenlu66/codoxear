from codoxear.rollout_tokens import _extract_token_observation


def test_oar_usage_is_cumulative_and_cache_is_not_double_counted():
    obs = _extract_token_observation([{"type": "oar_usage", "total": {"input": 100, "output": 20, "cacheRead": 30, "reasoning": 4}}])
    assert obs.public_token == {"context_tokens": 100, "total_tokens": 120, "reasoning_tokens": 4}


def test_oar_usage_requires_real_counts():
    assert not _extract_token_observation([{"type": "oar_usage", "total": {"input": True, "output": 2}}]).observed


def test_oar_event_usage_context_produces_canonical_context_snapshot():
    obs = _extract_token_observation([{
        "type": "oar_event",
        "seq": 13,
        "agentPath": [],
        "body": {"kind": "usage", "usage": {"context": {"tokens": 16164, "contextWindow": 1048576, "percent": 2}}},
    }])
    assert obs.observed
    token = obs.public_token
    assert token is not None
    assert token["tokens_in_context"] == 16164
    assert token["context_window"] == 1048576
    assert isinstance(token["percent_remaining"], int)
    assert isinstance(token["tokens_remaining"], int)
    assert 0 <= token["percent_remaining"] <= 100


def test_oar_event_usage_context_ignores_subagent_and_invalid_values():
    assert not _extract_token_observation([{
        "type": "oar_event",
        "seq": 13,
        "agentPath": ["child"],
        "body": {"kind": "usage", "usage": {"context": {"tokens": 16164, "contextWindow": 1048576}}},
    }]).observed
    assert not _extract_token_observation([{
        "type": "oar_event",
        "seq": 14,
        "agentPath": [],
        "body": {"kind": "usage", "usage": {"context": {"tokens": True, "contextWindow": 1048576}}},
    }]).observed
    assert not _extract_token_observation([{
        "type": "oar_event",
        "seq": 15,
        "agentPath": [],
        "body": {"kind": "usage", "usage": {"context": {"tokens": 100, "contextWindow": 0}}},
    }]).observed


def test_oar_usage_and_context_newest_wins():
    cumulative = {"type": "oar_usage", "total": {"input": 100, "output": 20}}
    context_event = {
        "type": "oar_event",
        "seq": 13,
        "agentPath": [],
        "body": {"kind": "usage", "usage": {"context": {"tokens": 16164, "contextWindow": 1048576}}},
    }
    obs_ctx_newest = _extract_token_observation([cumulative, context_event])
    assert obs_ctx_newest.public_token["tokens_in_context"] == 16164
    assert obs_ctx_newest.public_token["context_window"] == 1048576

    obs_cum_newest = _extract_token_observation([context_event, cumulative])
    assert obs_cum_newest.public_token == {"context_tokens": 100, "total_tokens": 120}
