import pytest

import ideal_ai
from ideal_ai import IdealSmolagentsWrapper, IdealUniversalLLMConnector


def test_package_exports():
    assert isinstance(ideal_ai.__version__, str) and ideal_ai.__version__
    assert IdealUniversalLLMConnector is not None
    assert IdealSmolagentsWrapper is not None


def test_connector_loads_default_config(connector):
    assert len(connector.default_families) > 0
    assert len(connector.default_model_configs) > 0


def test_resolve_openai_text(connector):
    cfg = connector.resolve_model_config("openai", "gpt-4o", "text")

    assert cfg["url"] == "https://api.openai.com/v1/chat/completions"
    assert cfg["headers"]["Authorization"] == "Bearer sk-test-key"
    assert cfg["api_key"] == "sk-test-key"
    for key in ("formatter", "caller", "parser"):
        assert callable(cfg[key])


def test_resolve_vision_uses_vision_family(connector):
    cfg = connector.resolve_model_config("openai", "gpt-4o", "vision")
    assert callable(cfg["formatter"])
    assert cfg["url"] == "https://api.openai.com/v1/chat/completions"


def test_resolve_infomaniak_interpolates_product_id(connector):
    cfg = connector.resolve_model_config("infomaniak", "mixtral", "text")
    assert cfg["url"] == "https://api.infomaniak.com/1/ai/1234/openai/chat/completions"


def test_resolve_ollama_uses_ollama_url():
    c = IdealUniversalLLMConnector(ollama_url="http://myhost:11434/")
    cfg = c.resolve_model_config("ollama", "llama3.2", "text")
    assert cfg["url"] == "http://myhost:11434/api/chat"


def test_resolve_unknown_model_raises(connector):
    with pytest.raises(ValueError, match="No configuration found"):
        connector.resolve_model_config("acme", "nope", "text")


def test_resolve_unsupported_modality_raises(connector):
    with pytest.raises(ValueError, match="does not support modality"):
        connector.resolve_model_config("openai", "tts-1", "text")


def test_resolve_unknown_family_raises():
    c = IdealUniversalLLMConnector(
        custom_models={"acme:chat": {"families": {"text": "no_such_family"}}}
    )
    with pytest.raises(ValueError, match="Unknown family"):
        c.resolve_model_config("acme", "chat", "text")


def test_resolve_missing_template_variable_raises():
    c = IdealUniversalLLMConnector(
        custom_models={
            "acme:chat": {
                "families": {"text": "openai_compatible"},
                "url_template": "https://api.acme.test/$missing_var",
            }
        }
    )
    with pytest.raises(ValueError, match="Missing template variable"):
        c.resolve_model_config("acme", "chat", "text")


def test_custom_model_registered_at_construction():
    c = IdealUniversalLLMConnector(
        api_keys={"acme": "acme-key"},
        custom_models={
            "acme:chat": {
                "families": {"text": "openai_compatible"},
                "url_template": "https://api.acme.test/chat",
                "api_key_name": "acme",
            }
        },
    )
    cfg = c.resolve_model_config("acme", "chat", "text")
    assert cfg["url"] == "https://api.acme.test/chat"
    assert cfg["headers"]["Authorization"] == "Bearer acme-key"


def test_register_model_at_runtime(connector):
    connector.register_model(
        "acme:fast",
        {
            "families": {"text": "openai_compatible"},
            "url_template": "https://api.acme.test/fast",
            "api_key_name": "openai",
        },
    )
    cfg = connector.resolve_model_config("acme", "fast", "text")
    assert cfg["url"] == "https://api.acme.test/fast"


def test_alias_resolution(connector):
    connector.register_alias("openai:gpt-4", "openai:gpt-4o")
    cfg = connector.resolve_model_config("openai", "gpt-4", "text")
    assert cfg["url"] == "https://api.openai.com/v1/chat/completions"


def test_malformed_alias_target_raises(connector):
    connector.register_alias("openai:gpt-4", "nocolon")
    with pytest.raises(ValueError, match="malformed key"):
        connector.resolve_model_config("openai", "gpt-4", "text")


def test_inheritance_between_models():
    c = IdealUniversalLLMConnector(
        custom_models={
            "acme:base": {
                "families": {"text": "openai_compatible"},
                "url_template": "https://api.acme.test/base",
                "api_key_name": "openai",
            },
            "acme:child": {"inherit_from": "base", "families": {"text": "openai_compatible"}},
        },
        api_keys={"openai": "sk-test-key"},
    )
    cfg = c.resolve_model_config("acme", "child", "text")
    assert cfg["url"] == "https://api.acme.test/base"
    assert "inherit_from" not in cfg


def test_inheritance_with_full_key():
    c = IdealUniversalLLMConnector(
        custom_models={
            "acme:base": {
                "families": {"text": "openai_compatible"},
                "url_template": "https://api.acme.test/base",
                "api_key_name": "openai",
            },
            "acme:child": {
                "inherit_from": "acme:base",
                "families": {"text": "openai_compatible"},
            },
        },
        api_keys={"openai": "sk-test-key"},
    )
    cfg = c.resolve_model_config("acme", "child", "text")
    assert cfg["url"] == "https://api.acme.test/base"


def test_real_config_inheritance_moonshot_latest(connector):
    child = connector.resolve_model_config("moonshot", "latest", "text")
    parent = connector.resolve_model_config("moonshot", "kimi-k2.6", "text")
    assert child["url"] == parent["url"]
    assert child["temperature"] == 1
    assert child["api_model_name"] == "kimi-k2.6"


LEGACY_MODEL_NAMES = [
    ("moonshot", "kimi-k2.5", "text", "kimi-k2.6"),
    ("moonshot", "kimi-k2-0905-preview", "text", "kimi-k2.6"),
    ("moonshot", "moonshot-v1-8k-vision-preview", "text", "kimi-k2.6"),
    ("xiaomi", "mimo-v2.5", "text", "mimo-v2.6-flash"),
    ("xiaomi", "mimo-v2.5-pro", "text", "mimo-v2.6-pro"),
    ("baidu", "ernie-3.5", "text", "ernie-4.0-8k"),
    ("minimax", "MiniMax-M2", "text", "MiniMax-M3"),
    ("alibaba", "qwen3-max", "text", "qwen-max"),
    ("openai", "gpt-3.5-turbo", "text", "gpt-4o-mini"),
    ("openai", "dall-e-3", "image_gen", "gpt-image-2"),
    ("alibaba", "qwen-turbo", "text", "qwen-flash"),
    ("alibaba", "qwen-image-max", "image_gen", "qwen-image-3.0"),
    ("deepseek", "v3", "text", "deepseek-v4-flash"),
    ("deepseek", "r1", "text", "deepseek-v4-pro"),
]


@pytest.mark.parametrize(
    ("provider", "model_id", "modality", "expected_model"), LEGACY_MODEL_NAMES
)
def test_legacy_model_names_still_resolve(connector, provider, model_id, modality, expected_model):
    cfg = connector.resolve_model_config(provider, model_id, modality)
    assert cfg["api_model_name"] == expected_model
    for key in ("formatter", "caller", "parser"):
        assert callable(cfg[key])


CURRENT_MODEL_CARDS = [
    ("google", "gemini-4-neon", "text"),
    ("google", "gemini-4-neon", "vision"),
    ("anthropic", "claude-haiku-5-5", "text"),
    ("anthropic", "claude-sonnet-5-5", "text"),
    ("anthropic", "claude-sonnet-5-5", "vision"),
    ("moonshot", "kimi-k3.1-pro", "text"),
    ("alibaba", "qwen4-max", "text"),
    ("alibaba", "qwen-image-3.0", "image_gen"),
    ("zhipu", "glm-5.4", "text"),
    ("zhipu", "glm-5.4", "vision"),
    ("zhipu", "glm-5.3", "text"),
    ("zhipu", "glm-5.3", "vision"),
    ("openai", "gpt-5.5", "text"),
    ("openai", "gpt-6.2-sol", "text"),
    ("openai", "gpt-image-2", "image_gen"),
    ("openai", "gpt-4o-mini", "text"),
    ("xai", "grok-4.7", "text"),
    ("openrouter", "auto", "text"),
    ("openrouter", "google/gemma-4-31b-it:free", "text"),
    ("openrouter", "nvidia/nemotron-3.5-lightning:free", "text"),
    ("openrouter", "openai/gpt-4o-mini", "text"),
]


@pytest.mark.parametrize(("provider", "model_id", "modality"), CURRENT_MODEL_CARDS)
def test_current_model_cards_resolve(connector, provider, model_id, modality):
    cfg = connector.resolve_model_config(provider, model_id, modality)
    for key in ("formatter", "caller", "parser"):
        assert callable(cfg[key])


def test_legacy_moonshot_alias_keeps_temperature(connector):
    cfg = connector.resolve_model_config("moonshot", "kimi-k2.5", "text")
    assert cfg["temperature"] == 1


def test_legacy_aliases_keep_vision(connector):
    for provider, model_id in [
        ("moonshot", "moonshot-v1-8k-vision-preview"),
        ("xiaomi", "mimo-v2.5"),
    ]:
        cfg = connector.resolve_model_config(provider, model_id, "vision")
        assert callable(cfg["formatter"])


def test_family_missing_parser_rejected(connector):
    c = IdealUniversalLLMConnector(
        custom_families={
            "broken_text": {
                "formatter": connector._format_for_openai_style,
                "caller": connector._call_http_post,
            }
        },
        custom_models={"acme:broken": {"families": {"text": "broken_text"}}},
    )
    with pytest.raises(ValueError, match="'parser' is missing"):
        c.resolve_model_config("acme", "broken", "text")


def test_resolution_is_cached(connector):
    cfg = connector.resolve_model_config("openai", "gpt-4o", "text")
    assert connector.resolve_model_config("openai", "gpt-4o", "text") is cfg


def test_local_server_without_api_key():
    c = IdealUniversalLLMConnector(
        custom_models={
            "mlx:local-model": {
                "families": {"text": "openai_compatible"},
                "url_template": "http://localhost:8080/v1/chat/completions",
            }
        }
    )
    cfg = c.resolve_model_config("mlx", "local-model", "text")
    assert cfg["url"] == "http://localhost:8080/v1/chat/completions"
    assert cfg["headers"] == {"Content-Type": "application/json"}
    assert "Authorization" not in cfg["headers"]


def test_missing_api_key_omits_auth_header():
    c = IdealUniversalLLMConnector(
        api_keys={},
        custom_models={
            "acme:chat": {
                "families": {"text": "openai_compatible"},
                "url_template": "https://api.acme.test/chat",
                "api_key_name": "acme",
            }
        },
    )
    cfg = c.resolve_model_config("acme", "chat", "text")
    assert "Authorization" not in cfg["headers"]
    assert cfg["headers"] == {"Content-Type": "application/json"}


def test_list_available_families(connector):
    grouped = connector.list_available_families()
    assert "openai_compatible" in grouped["text"]
    assert "openai_vision_compatible" in grouped["vision"]

    detailed = connector.list_available_families(include_models=True)
    family_data = detailed["text"]["openai_compatible"]
    model_names = [m["model"] if isinstance(m, dict) else m for m in family_data["models"]]
    assert "openai:gpt-4o" in model_names
