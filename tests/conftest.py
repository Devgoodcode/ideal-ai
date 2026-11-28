import pytest

from ideal_ai.connector import IdealUniversalLLMConnector


@pytest.fixture
def connector():
    return IdealUniversalLLMConnector(
        api_keys={
            "openai": "sk-test-key",
            "google": "google-test-key",
            "infomaniak": "ik-test-key",
            "infomaniak_product": "1234",
        }
    )
