from io import BytesIO

import pytest
from PIL import Image

from ideal_ai.connector import IdealUniversalLLMConnector


def png_bytes():
    buf = BytesIO()
    Image.new("RGB", (2, 2), color=(255, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


def jpeg_bytes():
    buf = BytesIO()
    Image.new("RGB", (2, 2), color=(0, 255, 0)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def fmt():
    return IdealUniversalLLMConnector()


MESSAGES = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hello"},
]


def test_formatters_honor_api_model_name(fmt):
    payload = fmt._format_for_openai_vision_style(
        model_id="old-name", api_model_name="new-name", prompt="p", image_bytes=png_bytes()
    )
    assert payload["model"] == "new-name"

    payload = fmt._format_for_anthropic(model_id="old-name", api_model_name="new-name", messages=MESSAGES)
    assert payload["model"] == "new-name"

    payload = fmt._format_for_anthropic_vision(
        model_id="old-name", api_model_name="new-name", prompt="p", image_bytes=png_bytes()
    )
    assert payload["model"] == "new-name"

    payload = fmt._format_for_openai_tts(model_id="old-name", api_model_name="new-name", text="hi")
    assert payload["model"] == "new-name"

    payload = fmt._format_for_qwen(model_id="old-name", api_model_name="new-name", messages=MESSAGES)
    assert payload["model"] == "new-name"


def test_anthropic_formatters_omit_temperature_when_null(fmt):
    payload = fmt._format_for_anthropic(model_id="claude-x", messages=MESSAGES, temperature=None)
    assert "temperature" not in payload
    assert payload["max_tokens"] == 1024

    payload = fmt._format_for_anthropic(model_id="claude-x", messages=MESSAGES)
    assert payload["temperature"] == 0.7

    payload = fmt._format_for_anthropic_vision(
        model_id="claude-x", prompt="p", image_bytes=png_bytes(), temperature=None
    )
    assert "temperature" not in payload


def test_format_for_image_gen_omits_null_params(fmt):
    payload = fmt._format_for_image_gen(
        model_id="gpt-image-2", prompt="p", quality=None, response_format=None
    )
    assert "quality" not in payload
    assert "response_format" not in payload
    assert payload["n"] == 1

    payload = fmt._format_for_image_gen(model_id="flux", prompt="p")
    assert payload["quality"] == "standard"
    assert payload["response_format"] == "b64_json"


def test_format_for_openai_style(fmt):
    payload = fmt._format_for_openai_style(model_id="gpt-4o", messages=MESSAGES)
    assert payload["model"] == "gpt-4o"
    assert payload["messages"] == MESSAGES
    assert payload["temperature"] == 0.1

    payload = fmt._format_for_openai_style(
        model_id="gpt-4o", api_model_name="gpt-4o-mini", messages=MESSAGES, temperature=0.5
    )
    assert payload["model"] == "gpt-4o-mini"
    assert payload["temperature"] == 0.5


def test_format_for_google_text(fmt):
    payload = fmt._format_for_google_text(messages=MESSAGES)
    assert payload["messages"] == MESSAGES
    assert payload["temperature"] == 0.7


def test_format_for_huggingface(fmt):
    payload = fmt._format_for_huggingface(messages=MESSAGES)
    assert payload["inputs"] == "Hello"
    assert payload["parameters"] == {"temperature": 0.7}


def test_format_for_qwen(fmt):
    payload = fmt._format_for_qwen(model_id="qwen-max", messages=MESSAGES)
    assert payload["model"] == "qwen-max"
    assert payload["input"] == {"messages": MESSAGES}
    assert payload["parameters"] == {"temperature": 0.7}


def test_format_for_ollama(fmt):
    payload = fmt._format_for_ollama(model_id="llama3.2", messages=MESSAGES)
    assert payload["model"] == "llama3.2"
    assert payload["stream"] is False
    assert payload["options"] == {"temperature": 0.7}

    with_images = [{"role": "user", "content": "look", "images": ["abc"]}]
    payload = fmt._format_for_ollama(model_id="llava", messages=with_images)
    assert payload["messages"] == with_images


def test_format_for_anthropic(fmt):
    payload = fmt._format_for_anthropic(model_id="claude-3", messages=MESSAGES)
    assert payload["model"] == "claude-3"
    assert payload["system"] == "You are helpful."
    assert payload["messages"] == [{"role": "user", "content": "Hello"}]
    assert payload["max_tokens"] == 1024
    assert payload["temperature"] == 0.7


def test_format_for_openai_vision_style(fmt):
    payload = fmt._format_for_openai_vision_style(
        model_id="gpt-4o", prompt="what?", image_bytes=png_bytes()
    )
    content = payload["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "what?"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    with pytest.raises(ValueError, match="Image bytes missing"):
        fmt._format_for_openai_vision_style(model_id="gpt-4o", prompt="what?", image_bytes=None)


def test_format_for_anthropic_vision_detects_media_type(fmt):
    payload = fmt._format_for_anthropic_vision(
        model_id="claude-3", prompt="what?", image_bytes=png_bytes()
    )
    source = payload["messages"][0]["content"][0]["source"]
    assert source["media_type"] == "image/png"
    assert source["type"] == "base64"

    payload = fmt._format_for_anthropic_vision(
        model_id="claude-3", prompt="what?", image_bytes=jpeg_bytes()
    )
    assert payload["messages"][0]["content"][0]["source"]["media_type"] == "image/jpeg"

    with pytest.raises(ValueError, match="Image bytes missing"):
        fmt._format_for_anthropic_vision(model_id="claude-3", prompt="what?", image_bytes=None)


def test_format_for_google_vision(fmt):
    img = Image.new("RGB", (2, 2))
    payload = fmt._format_for_google_vision(prompt="what?", image_object_pil=img)
    assert payload["content"] == ["what?", img]

    with pytest.raises(ValueError, match="PIL image object missing"):
        fmt._format_for_google_vision(prompt="what?", image_object_pil=None)


def test_format_for_ollama_vision(fmt):
    payload = fmt._format_for_ollama_vision(
        model_id="llava", prompt="what?", image_bytes=b"\x01\x02"
    )
    assert payload["stream"] is False
    assert payload["messages"][0]["images"] == ["AQI="]


def test_format_for_ollama_vision_generate(fmt):
    payload = fmt._format_for_ollama_vision_generate(
        model_id="gemma3", prompt="what?", image_bytes=b"\x01\x02"
    )
    assert payload["prompt"] == "what?"
    assert payload["images"] == ["AQI="]
    assert payload["stream"] is False


def test_format_for_whisper(fmt):
    assert fmt._format_for_whisper() == {"model": "whisper"}
    assert fmt._format_for_whisper(language="fr") == {"model": "whisper", "language": "fr"}


def test_format_for_openai_tts(fmt):
    payload = fmt._format_for_openai_tts(model_id="tts-1", text="hi")
    assert payload == {
        "model": "tts-1",
        "input": "hi",
        "voice": "alloy",
        "response_format": "mp3",
    }

    payload = fmt._format_for_openai_tts(
        model_id="tts-1", text="hi", voice="nova", response_format="opus", speed=1.2
    )
    assert payload["voice"] == "nova"
    assert payload["response_format"] == "opus"
    assert payload["speed"] == 1.2


def test_format_for_image_gen(fmt):
    payload = fmt._format_for_image_gen(model_id="dall-e-3", prompt="a cat")
    assert payload == {
        "model": "dall-e-3",
        "prompt": "a cat",
        "n": 1,
        "size": "1024x1024",
        "quality": "standard",
        "response_format": "b64_json",
    }

    payload = fmt._format_for_image_gen(
        model_id="dall-e-3", prompt="a cat", num_images=9, width=512, height=256
    )
    assert payload["n"] == 5
    assert payload["size"] == "512x256"

    payload = fmt._format_for_image_gen(model_id="flux", prompt="a cat", num_images=0)
    assert payload["n"] == 1

    payload = fmt._format_for_image_gen(
        model_id="flux",
        prompt="a cat",
        negative_prompt="dog",
        style="anime",
        guidance_scale="7.5",
        response_format="url",
    )
    assert payload["negative_prompt"] == "dog"
    assert payload["style"] == "anime"
    assert payload["guidance_scale"] == 7.5
    assert payload["response_format"] == "url"


def test_format_for_alibaba_video_gen(fmt):
    payload = fmt._format_for_alibaba_video_gen(model_id="wan2.1", prompt="a wave")
    assert payload["model"] == "wan2.1"
    assert payload["input"] == {"prompt": "a wave"}
    assert payload["parameters"] == {"size": "832*480", "prompt_extend": True}

    payload = fmt._format_for_alibaba_video_gen(
        model_id="wan2.1", prompt="a wave", size="1280*720", style="cinematic"
    )
    assert payload["parameters"]["size"] == "1280*720"
    assert payload["parameters"]["style"] == "cinematic"


def test_format_for_ollama_image_gen(fmt):
    payload = fmt._format_for_ollama_image_gen(model_id="dolphin", prompt="a cat")
    assert payload == {
        "model": "dolphin",
        "prompt": "a cat",
        "stream": False,
        "options": {"temperature": 0.7},
    }
