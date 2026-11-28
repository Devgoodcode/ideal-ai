import json
from types import SimpleNamespace

import pytest

from ideal_ai.connector import IdealUniversalLLMConnector


@pytest.fixture
def p():
    return IdealUniversalLLMConnector()


def test_parse_openai_style(p):
    raw = {"choices": [{"message": {"content": "Hello"}}]}
    assert p._parse_openai_style(raw) == "Hello"
    assert p._parse_openai_style({"choices": []}) is None
    assert p._parse_openai_style(None) is None


def test_parse_google(p):
    assert p._parse_google(SimpleNamespace(text="Hi")) == "Hi"
    assert p._parse_google({"text": "Hi"}) == "Hi"
    assert p._parse_google(SimpleNamespace(text=None)) is None


def test_parse_qwen(p):
    assert p._parse_qwen({"output": {"text": "Bonjour"}}) == "Bonjour"
    assert p._parse_qwen({}) is None


def test_parse_ollama(p):
    assert p._parse_ollama({"message": {"content": "Salut"}}) == "Salut"
    assert p._parse_ollama({}) is None


def test_parse_ollama_generate(p):
    assert p._parse_ollama_generate({"response": "OK"}) == "OK"
    assert p._parse_ollama_generate({}) is None


def test_parse_ollama_image(p):
    assert p._parse_ollama_image({"image": "b64data"}) == ["b64data"]
    assert p._parse_ollama_image({}) == []


def test_parse_huggingface(p):
    assert p._parse_huggingface([{"generated_text": "hey"}]) == "hey"
    assert p._parse_huggingface([]) is None


def test_parse_anthropic(p):
    raw = {"content": [{"type": "text", "text": "Claude here"}]}
    assert p._parse_anthropic(raw) == "Claude here"
    assert p._parse_anthropic({"content": []}) is None
    assert p._parse_anthropic({}) is None


def test_parse_whisper_final_response(p):
    assert p._parse_whisper_final_response('{"text": "bonjour"}') == "bonjour"
    assert p._parse_whisper_final_response("texte brut") == "texte brut"
    assert p._parse_whisper_final_response({"text": "coucou"}) == "coucou"
    assert p._parse_whisper_final_response({"data": '{"text": "via data"}'}) == "via data"
    assert p._parse_whisper_final_response({"result": "via result"}) == "via result"
    assert p._parse_whisper_final_response({}) is None
    assert p._parse_whisper_final_response(42) is None


def test_parse_minimax_clean(p):
    open_tag = chr(60) + "think" + chr(62)
    close_tag = chr(60) + chr(47) + "think" + chr(62)
    content = f"visible {open_tag}hidden{close_tag} end"

    raw = {"choices": [{"message": {"content": content}}]}
    cleaned = p._parse_minimax_clean(raw)
    assert "visible" in cleaned
    assert "end" in cleaned
    assert "hidden" not in cleaned

    assert p._parse_minimax_clean({"choices": []}) is None


def test_parse_audio_output(p):
    assert p._parse_audio_output(b"\x00\x01") == b"\x00\x01"
    with pytest.raises(TypeError):
        p._parse_audio_output("not bytes")


def test_parse_image_gen_response_openai(p):
    raw = {"data": [{"url": "https://img/1.png"}, {"b64_json": "aaa"}]}
    assert p._parse_image_gen_response(raw) == ["https://img/1.png", "aaa"]


def test_parse_image_gen_response_alibaba(p):
    raw = {"output": {"results": [{"url": "https://img/2.png"}]}}
    assert p._parse_image_gen_response(raw) == ["https://img/2.png"]

    raw = {"output": {"url": "https://img/3.png"}}
    assert p._parse_image_gen_response(raw) == ["https://img/3.png"]

    raw = {
        "output": {
            "choices": [{"message": {"content": [{"image": "b64img"}]}}]
        }
    }
    assert p._parse_image_gen_response(raw) == ["b64img"]


def test_parse_image_gen_response_edge_cases(p):
    assert p._parse_image_gen_response("not a dict") is None
    assert p._parse_image_gen_response({}) is None


def test_parse_alibaba_video_gen(p):
    raw = {"output": {"task_status": "SUCCEEDED", "video_url": "https://v/1.mp4"}}
    assert p._parse_alibaba_video_gen(raw) == ["https://v/1.mp4"]

    raw = {"output": {"task_status": "SUCCEEDED", "results": [{"url": "https://v/2.mp4"}]}}
    assert p._parse_alibaba_video_gen(raw) == ["https://v/2.mp4"]

    assert p._parse_alibaba_video_gen({"output": {"task_status": "FAILED"}}) == []
    assert p._parse_alibaba_video_gen(None) == []
