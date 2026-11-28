from types import SimpleNamespace

import pytest
import requests

from ideal_ai.connector import IdealUniversalLLMConnector


def png_b64():
    import base64
    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (2, 2), color=(0, 0, 255)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def assert_silent(capsys):
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def make_fake_connector(default_parser=None, custom_parsers=None):
    base = IdealUniversalLLMConnector()

    def fake_formatter(**context):
        return {"model": context.get("model_id"), "messages": context.get("messages")}

    def fake_caller(payload, **context):
        return {"choices": [{"message": {"content": "ok"}}]}

    family = {
        "formatter": fake_formatter,
        "caller": fake_caller,
        "parser": default_parser or base._parse_openai_style,
    }
    return IdealUniversalLLMConnector(
        custom_families={"fake_text": family},
        custom_models={"acme:chat": {"families": {"text": "fake_text"}}},
        parsers=custom_parsers,
    )


def test_save_base64_image_is_quiet(capsys, tmp_path):
    out = tmp_path / "img.png"
    assert IdealUniversalLLMConnector.save_base64_image(png_b64(), str(out)) is True
    assert_silent(capsys)

    assert IdealUniversalLLMConnector.save_base64_image("!!!", str(out)) is False
    assert_silent(capsys)


def test_download_image_is_quiet(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(
        requests,
        "get",
        lambda url, timeout=None: SimpleNamespace(
            content=b"IMGDATA", raise_for_status=lambda: None
        ),
    )
    out = tmp_path / "dl.png"
    assert IdealUniversalLLMConnector.download_image_from_url("https://img/1.png", str(out)) is True
    assert_silent(capsys)


def test_invoke_image_config_error_is_quiet(capsys):
    c = IdealUniversalLLMConnector()
    with pytest.raises(ValueError):
        c.invoke_image("acme", "nope", b"\x01\x02", "what?")
    assert_silent(capsys)


def test_invoke_audio_config_error_is_quiet(capsys):
    c = IdealUniversalLLMConnector()
    with pytest.raises(ValueError):
        c.invoke_audio("acme", "nope", "/tmp/does-not-exist.wav")
    assert_silent(capsys)


def failing_parser(raw):
    raise RuntimeError("boom")


def test_custom_parser_failure_is_quiet(capsys):
    c = make_fake_connector(custom_parsers={"acme:chat": failing_parser})
    result = c.invoke("acme", "chat", [{"role": "user", "content": "hi"}])
    assert result["text"] == "ok"
    assert_silent(capsys)


def test_default_parser_failure_is_quiet(capsys):
    c = make_fake_connector(default_parser=failing_parser)
    result = c.invoke("acme", "chat", [{"role": "user", "content": "hi"}])
    assert result["text"] is None
    assert "error" in result
    assert_silent(capsys)


def test_debug_mode_still_prints(capsys):
    c = make_fake_connector()
    c.invoke("acme", "chat", [{"role": "user", "content": "hi"}], debug=True)
    captured = capsys.readouterr()
    assert "[DEBUG INVOKE]" in captured.out


class BrokenMessage:
    @property
    def content(self):
        raise RuntimeError("boom")

    def __str__(self):
        return "fallback"


def test_message_conversion_failure_is_quiet(capsys):
    c = IdealUniversalLLMConnector()
    out = c._ensure_converted([BrokenMessage()])
    assert out == [{"role": "user", "content": "fallback"}]
    assert_silent(capsys)
