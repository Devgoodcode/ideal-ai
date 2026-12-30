from unittest.mock import patch

import pytest

from ideal_ai import IdealUniversalLLMConnector


@pytest.mark.parametrize(
    "provider, model, url",
    [
        ("openai", "gpt-4o-mini", "https://api.openai.com/v1/chat/completions"),
        ("cheaperinference", "gpt-4o-mini", "https://api.cheaperinference.com/v1/chat/completions"),
        ("freeai", "auto/chat:free", "https://www.freeai.com/api/v1/chat/completions"),
        ("freeai", "auto/coding:free", "https://www.freeai.com/api/v1/chat/completions"),
        ("freeai", "auto/reasoning:free", "https://www.freeai.com/api/v1/chat/completions"),
    ],
)
def test_text_route_uses_selected_provider(provider, model, url):
    keys = {"openai": "original", "cheaperinference": "paid", "freeai": "free"}
    connector = IdealUniversalLLMConnector(api_keys=keys)
    messages = [{"role": "user", "content": "Hello"}]

    with patch("ideal_ai.connector.requests.post") as post:
        post.return_value.json.return_value = {"choices": [{"message": {"content": "Hi"}}]}
        result = connector.invoke(provider, model, messages)

    assert result["text"] == "Hi"
    post.assert_called_once()
    args, kwargs = post.call_args
    assert args == (url,)
    assert kwargs["headers"]["Authorization"] == f"Bearer {keys[provider]}"
    assert kwargs["json"]["model"] == model
    assert kwargs["json"]["messages"] == messages


@pytest.mark.parametrize(
    "provider, model", [("cheaperinference", "gpt-4o-mini"), ("freeai", "auto/chat:free")]
)
@pytest.mark.parametrize("key", [None, "  "])
def test_text_route_requires_its_own_key(provider, model, key):
    keys = {"openai": "original", "cheaperinference": "paid", "freeai": "free"}
    keys[provider] = key
    connector = IdealUniversalLLMConnector(api_keys=keys)

    with patch("ideal_ai.connector.requests.post") as post:
        with pytest.raises(ValueError, match=f"API key '{provider}'"):
            connector.invoke(provider, model, [{"role": "user", "content": "Hello"}])
        post.assert_not_called()
