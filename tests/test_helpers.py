from io import BytesIO
from types import SimpleNamespace

import pytest
import requests
from PIL import Image

from ideal_ai.connector import IdealUniversalLLMConnector


@pytest.fixture
def c():
    return IdealUniversalLLMConnector()


def png_b64():
    import base64

    buf = BytesIO()
    Image.new("RGB", (2, 2), color=(0, 0, 255)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def test_save_base64_image(c, tmp_path):
    out = tmp_path / "img.png"
    assert IdealUniversalLLMConnector.save_base64_image(png_b64(), str(out)) is True
    assert out.exists()
    assert Image.open(out).size == (2, 2)


def test_save_base64_image_with_data_uri_prefix(c, tmp_path):
    out = tmp_path / "img.png"
    data_uri = f"data:image/png;base64,{png_b64()}"
    assert IdealUniversalLLMConnector.save_base64_image(data_uri, str(out)) is True
    assert out.exists()


def test_save_base64_image_invalid_input(c, tmp_path):
    out = tmp_path / "bad.png"
    assert IdealUniversalLLMConnector.save_base64_image("!!!", str(out)) is False
    assert not out.exists()


def test_download_image_from_url(monkeypatch, tmp_path):
    monkeypatch.setattr(
        requests,
        "get",
        lambda url, timeout=None: SimpleNamespace(
            content=b"IMGDATA", raise_for_status=lambda: None
        ),
    )
    out = tmp_path / "dl.png"
    assert IdealUniversalLLMConnector.download_image_from_url("https://img/1.png", str(out)) is True
    assert out.read_bytes() == b"IMGDATA"


def test_download_image_from_url_error(monkeypatch, tmp_path):
    def failing_get(url, timeout=None):
        raise ConnectionError("network down")

    monkeypatch.setattr(requests, "get", failing_get)
    out = tmp_path / "dl.png"
    assert IdealUniversalLLMConnector.download_image_from_url("https://img/1.png", str(out)) is False
    assert not out.exists()


def test_mask_sensitive_data(c):
    data = {
        "api_key": "sk-secret",
        "model": "gpt-4o",
        "nested": {"token": "t-123", "name": "ok"},
        "items": [{"password": "pwd", "label": "safe"}],
    }
    masked = c._mask_sensitive_data(data)
    assert masked["api_key"] == "***MASKED***"
    assert masked["model"] == "gpt-4o"
    assert masked["nested"]["token"] == "***MASKED***"
    assert masked["nested"]["name"] == "ok"
    assert masked["items"][0]["password"] == "***MASKED***"
    assert masked["items"][0]["label"] == "safe"


def test_mask_api_key_in_headers(c):
    headers = {
        "Authorization": "Bearer abcdef123456",
        "x-api-key": "short",
        "Content-Type": "application/json",
    }
    safe = c._mask_api_key_in_headers(headers)
    assert safe["Authorization"] == "...123456"
    assert safe["x-api-key"] == "***"
    assert safe["Content-Type"] == "application/json"


def test_ensure_converted(c):
    assert c._ensure_converted([]) == []

    assert c._ensure_converted(["hello"]) == [{"role": "user", "content": "hello"}]

    msg = {"role": "assistant", "content": "hi"}
    assert c._ensure_converted([msg]) == [msg]

    duck = SimpleNamespace(role="assistant", content="hey")
    assert c._ensure_converted([duck]) == [{"role": "assistant", "content": "hey"}]

    content_only = SimpleNamespace(content="only")
    assert c._ensure_converted([content_only]) == [{"role": "user", "content": "only"}]


def test_ensure_converted_translates_tool_roles(c):
    out = c._ensure_converted([{"role": "tool-call", "content": "call x"}])
    assert out == [{"role": "assistant", "content": "call x"}]

    out = c._ensure_converted([{"role": "tool-response", "content": "result"}])
    assert out == [{"role": "user", "content": "Tool output: result"}]

    out = c._ensure_converted([{"role": "tool", "content": "Tool output: z"}])
    assert out == [{"role": "user", "content": "Tool output: z"}]


def test_sanitize_messages_for_strict_apis(c):
    assert IdealUniversalLLMConnector._sanitize_messages_for_strict_apis([]) == []

    messages = [
        {"role": "user", "content": "a"},
        {"role": "user", "content": "b"},
        {"role": "assistant", "content": "c"},
    ]
    sanitized = IdealUniversalLLMConnector._sanitize_messages_for_strict_apis(messages)
    assert len(sanitized) == 2
    assert sanitized[0] == {"role": "user", "content": "a\n\nb"}
    assert sanitized[1] == {"role": "assistant", "content": "c"}
