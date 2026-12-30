# 🔌 Ideal AI - Universal Python LLM Connector

> **One Connector to Rule Them All**

A production-ready, Open Source **Python LLM Connector** providing a unified interface for **Text, Vision, Audio, Image & Video** across 15+ providers (Ollama, OpenAI, DeepSeek, Anthropic, Qwen, Xiaomi, xAI, Alibaba, Baidu, Minimax, Zhipu AI (Z.AI), Google, Infomaniak, etc.).

Features **dynamic model injection** (add new providers at runtime without code changes) and native support for **Smolagents** & **LangChain** workflows.

[![PyPI version](https://img.shields.io/pypi/v/ideal-ai.svg)](https://pypi.org/project/ideal-ai/)
[![CI](https://github.com/Devgoodcode/ideal-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Devgoodcode/ideal-ai/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/ideal-ai.svg)](https://pypi.org/project/ideal-ai/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Devgoodcode/ideal-ai/blob/main/examples/demo_ideal_universal_connector.ipynb)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/Idealcom/ideal-ai-llm-connector-demo)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

## ✨ Features

- **🔗 Universal LLM Connector** - One unified interface for 15+ providers (OpenAI, Ollama, Anthropic, DeepSeek, Google, Xiaomi, Baidu, Minimax, xAI, Zhipu AI, Alibaba, etc.).
- **🎯 Multi-Modal Powerhouse** - Text, Vision, Audio (STT), Image Gen, Video Gen (Wan 2.1), Speech (TTS).
- **💉 Dynamic Model Injection** - Register new models or providers at runtime without changing source code.
- **🤖 Agent & Workflow Ready** - Native wrapper for **Smolagents** and fully compatible with **LangChain** / **LangGraph**.
- **🎙️ Native Voice Chat** - Ready-to-use pipeline for full audio-to-audio interaction.
- **🛡️ Production-Grade** - Robust error handling, async polling (for Video/Audio), and binary management.
- **💼 100% Open Source** - Apache 2.0 License, free for commercial use.
- **📦 PIP-Installable** - `pip install ideal-ai`

## 📺 See it in action

[![Watch the Demo](https://img.youtube.com/vi/f1DwFRpo2HA/0.jpg)](https://www.youtube.com/watch?v=f1DwFRpo2HA)

> *One Connector to Rule Them All. Watch the full demo (2.50 min).*

## 🚀 Quick Start

### Installation

```bash
pip install ideal-ai
```

### Basic Usage

```python
from ideal_ai import IdealUniversalLLMConnector
import os

# Initialize with your API keys
connector = IdealUniversalLLMConnector(
    api_keys={
        "openai": os.getenv("OPENAI_API_KEY"),
        "google": os.getenv("GOOGLE_API_KEY"),
        "anthropic": os.getenv("ANTHROPIC_API_KEY"),
    }
)

# Text generation
response = connector.invoke(
    provider="openai",
    model_id="gpt-4o",
    messages=[{"role": "user", "content": "Explain quantum computing simply."}]
)
print(response["text"])

# Vision (multimodal)
with open("image.jpg", "rb") as f:
    image_bytes = f.read()

analysis = connector.invoke_image(
    provider="google",
    model_id="gemini-2.5-flash",
    image_input=image_bytes,
    prompt="What's in this image?"
)
print(analysis["text"])

# Image generation
result = connector.invoke_image_generation(
    provider="openai",
    model_id="gpt-image-2",
    prompt="A futuristic robot in a cyberpunk city"
)
# result["images"] contains base64 or URLs
```

## 🎯 Pre-Configured Providers & Models – Fully Extensible (Inject Any Provider/Model at Runtime)

The following providers are pre-registered in `config.json` for immediate use.
**Note:** You can easily **inject any other model** or provider (OpenAI-compatible, Ollama, etc.) at runtime without changing the package code.

| Provider | Text | Vision | Audio | Speech | Image Gen | Video Gen |
|----------|:----:|:------:|:-----:|:------:|:---------:|:---------:|
| **OpenAI** | ✅<br><small>gpt-4o-mini, gpt-4o, gpt-5, 5.5, 6.2-sol</small> | ✅<br><small>gpt-4o-mini, gpt-4o, gpt-5.5</small> | - | ✅<br><small>tts-1</small> | ✅<br><small>gpt-image-2</small> | - |
| **Google** | ✅<br><small>gemini-2.5-flash, gemini-4-neon</small> | ✅<br><small>gemini-2.5-flash, gemini-4-neon</small> | - | - | - | - |
| **Anthropic** | ✅<br><small>claude-haiku-4-5, haiku-5-5, sonnet-5-5</small> | ✅<br><small>claude-haiku-5-5, sonnet-5-5</small> | - | - | - | - |
| **Ollama** | ✅<br><small>llama3.2, r1, qwen3</small> | ✅<br><small>gemma3, llava, qwen3-vl</small> | - | - | ✅<br><small>flux2 (4b/9b), z-image</small> | - |
| **Alibaba** | ✅<br><small>qwen4-max, qwen-max, qwen-plus, qwen3.6-35b</small> | ✅<br><small>qwen3.6-35b</small> | - | - | ✅<br><small>qwen-image-3.0</small> | ✅<br><small>wan2.1-2.5</small> |
| **Infomaniak** | ✅<br><small>apertus-70b, mixtral</small> | - | ✅<br><small>whisper</small> | - | ✅<br><small>flux-schnell</small> | - |
| **DeepSeek** | ✅<br><small>V4-Pro, V4-Flash</small> | - | - | - | - | - |
| **Moonshot** | ✅<br><small>kimi-k2.6, kimi-k3, kimi-k3.1-pro</small> | ✅<br><small>kimi-k2.6</small> | - | - | - | - |
| **Zhipu AI** | ✅<br><small>glm-4.7, glm-5.3, glm-5.4</small> | ✅<br><small>glm-4.7, glm-5.3, glm-5.4</small> | - | - | - | - |
| **Baidu** | ✅<br><small>ernie-4.0-8k, ernie-5.1</small> | - | - | - | - | - |
| **Perplexity** | ✅<br><small>sonar</small> | - | - | - | - | - |
| **Hugging Face** | ✅<br><small>gpt-oss-120b</small> | - | - | - | - | - |
| **MiniMax** | ✅<br><small>MiniMax-M3</small> | - | - | - | - | - |
| **Mistral** | ✅<br><small>Small 4</small> | - | - | - | - | - |
| **xAI** | ✅<br><small>Grok 4, Grok 4.7</small> | - | - | - | - | - |
| **Xiaomi** | ✅<br><small>MiMo-V2.6-Flash, V2.6-Pro</small> | ✅<br><small>MiMo-V2.6-Flash, V2.6-Pro</small> | - | - | - | - |
| **OpenRouter** | ✅<br><small>auto, 470+ models (incl. free)</small> | - | - | - | - | - |
| **Cheaper Inference** | ✅<br><small>gpt-4o-mini</small> | - | - | - | - | - |
| **FreeAI** | ✅<br><small>Auto chat, coding, reasoning</small> | - | - | - | - | - |


## 📚 Advanced Usage

### Adding Custom Models at Runtime

The power of Ideal AI is its extensibility. Add any model without modifying source code:

```python
# Define your custom model configuration
custom_model = {
    "myprovider:custom-model": {
        "api_key_name": "myprovider",
        "families": {
            "text": "openai_compatible"  # Reuse existing recipe
        },
        "url_template": "https://api.myprovider.com/v1/chat/completions"
    }
}

# Initialize connector with custom model
connector = IdealUniversalLLMConnector(
    api_keys={"myprovider": "your-api-key"},
    custom_models=custom_model
)

# Use it immediately
response = connector.invoke("myprovider", "custom-model", messages)
```

**Local servers work the same way** — mlx-serve, vLLM, llama.cpp and LM Studio all speak the OpenAI-compatible API:

```python
local_model = {
    "mlx:qwen3.5-4b": {
        "families": { "text": "openai_compatible" },
        "url_template": "http://localhost:8080/v1/chat/completions"  # mlx-serve
    }
}
connector = IdealUniversalLLMConnector(custom_models=local_model)
response = connector.invoke("mlx", "qwen3.5-4b", messages)
```

Default ports: **mlx-serve** `8080`, **vLLM** `8000`, **llama.cpp** `8080`, **LM Studio** `1234`. Ollama also exposes an OpenAI-compatible `/v1` endpoint.

**Choosing an OpenRouter model** — browse [openrouter.ai/models](https://openrouter.ai/models), copy the model id (e.g. `deepseek/deepseek-chat-v3-0324:free`) and register it exactly like above with `url_template: "https://openrouter.ai/api/v1/chat/completions"`. Or simply call `openrouter:auto` — it picks the best model for each request automatically.

### Selecting a text route

Use `cheaperinference` to run `gpt-4o-mini` through [Cheaper Inference](https://www.cheaperinference.com/docs) with paid usage. Selecting `openai` for the same model still calls OpenAI. [FreeAI](https://www.freeai.com/docs) selects a backend per request. Some providers may train on inputs, so [review the data policy](https://www.freeai.com/privacy) before sending code or sensitive text.

Pass the selected provider's key explicitly. These entries set `requires_api_key` to reject a missing or blank key before sending the prompt.

```python
import os
from ideal_ai import IdealUniversalLLMConnector

provider, model = "freeai", "auto/chat:free"
# For the paid route, use provider, model = "cheaperinference", "gpt-4o-mini"
connector = IdealUniversalLLMConnector(api_keys={
    "freeai": os.getenv("FREEAI_API_KEY"),
    "cheaperinference": os.getenv("CHEAPER_INFERENCE_API_KEY"),
})
messages = [{"role": "user", "content": "Why does ice float?"}]
print(connector.invoke(provider, model, messages)["text"])
```

### Dynamic Model Injection

```python
# Add model after initialization
connector.register_model(
    "provider:new-model",
    {
        "families": {"text": "openai_compatible"},
        "url_template": "https://api.example.com/chat"
    }
)
```

### Audio Transcription

```python
# Transcribe audio with Infomaniak Whisper
transcription = connector.invoke_audio(
    provider="infomaniak",
    model_id="whisper",
    audio_file_path="recording.m4a",
    language="en"
)
print(transcription["text"])
```

### Speech Synthesis (TTS)

```python
# Generate speech from text
audio_result = connector.invoke_speech_generation(
    provider="openai",
    model_id="tts-1",
    text="Hello, this is a test.",
    voice="nova"
)

# Save audio file
with open("output.mp3", "wb") as f:
    f.write(audio_result["audio_bytes"])
```

### Video Generation

```python
# Generate video with Alibaba Wan (async polling handled automatically)
video_result = connector.invoke_video_generation(
    provider="alibaba",
    model_id="wan2.1-t2v-turbo",
    prompt="A robot walking in a futuristic city",
    size="1280*720"
)
print(f"Video URL: {video_result['videos'][0]}")
```

## 🤖 Smolagents Integration

Perfect for building AI agents:

```python
from ideal_ai import IdealUniversalLLMConnector, IdealSmolagentsWrapper
from smolagents import CodeAgent

connector = IdealUniversalLLMConnector(api_keys={...})

# Wrap for smolagents
model = IdealSmolagentsWrapper(
    connector=connector,
    provider="openai",
    model_id="gpt-4o"
)

# Use with any smolagents agent
agent = CodeAgent(tools=[...], model=model)
agent.run("Build a web scraper for news articles")
```

## 🦜🔗 LangChain & LangGraph Ready

Ideal AI fits perfectly into **LangGraph** nodes or **LangChain** workflows. No complex wrappers needed—just call it directly inside your nodes.

> ✅ Both integrations (**smolagents** and **LangChain / LangGraph**) are demonstrated and tested live in the demo notebook (step 🔟) — re-verified at every release.

```python
from ideal_ai import IdealUniversalLLMConnector
from langgraph.graph import StateGraph

connector = IdealUniversalLLMConnector(api_keys={...})

# Use directly in a LangGraph node
def chatbot_node(state):
    response = connector.invoke(
        provider="deepseek",       # Switch provider instantly!
        model_id="v4-flash",
        messages=state["messages"]
    )
    return {"messages": [response["text"]]}

# Build your graph...
workflow = StateGraph(dict)
workflow.add_node("chatbot", chatbot_node)
```

---

## 🏗️ Clean Architecture & Enterprise Patterns

`ideal-ai` is built to be modular. For production applications, you can easily wrap it in a **Service Layer** to centralize your AI logic.

This approach gives you absolute control to **inject custom parsers**, **switch providers dynamically** (e.g., using Ollama for local development and OpenAI for production), and keep your business logic clean.

### The Pattern: `AIService` Wrapper

```python
# src/services/ai_service.py
from ideal_ai import IdealUniversalLLMConnector
import os


class AIService:
    """
    Centralized Service for AI interactions.
    Use this layer to manage environment-specific logic (Dev vs Prod).
    """
    def __init__(self):
        # Initialize the engine once
        self._engine = IdealUniversalLLMConnector(
            api_keys={
                "openai": os.getenv("OPENAI_API_KEY")
            }
        )

    def chat_with_user(self, user_message: str) -> str:
        """
        Your app's simplified contract.
        Centralizes the decision of which model/provider to use.
        """
        # Logic: Use free local model for Dev, powerful model for Prod
        is_prod = os.getenv("ENV") == "production"
        provider = "openai" if is_prod else "ollama"
        model = "gpt-4o" if is_prod else "llama3.2"

        response = self._engine.invoke(
            provider=provider,
            model_id=model,
            messages=[{"role": "user", "content": user_message}]
        )
        return response["text"]
```

### Benefits of This Pattern

- ✅ **Separation of Concerns** - Business logic stays clean
- ✅ **Environment-Aware** - Dev uses local models, Prod uses powerful APIs
- ✅ **Provider Abstraction** - Swap providers without touching your code
- ✅ **Testable** - Mock the service layer easily
- ✅ **Maintainable** - All AI logic in one place

---

## 🔧 Configuration System

Ideal AI uses a two-level configuration system:

1. **Families (Recipes)** - Define how to interact with API types
2. **Models (Cards)** - Define which family each model uses for each modality

All default configurations are stored in `config.json` and can be extended without touching Python code.

### Custom Parser Example

If a provider's response format is non-standard:

```python
# Define custom parser
def my_parser(raw_response):
    return raw_response["data"]["content"]["text"]

# Inject it
connector = IdealUniversalLLMConnector(
    parsers={"provider:model": my_parser}
)
```

## 🐛 Debugging

Enable debug mode to inspect payloads and responses:

```python
response = connector.invoke(
    provider="openai",
    model_id="gpt-4o",
    messages=[...],
    debug=True  # Shows raw API calls and responses
)
```

## 📦 Installation from Source

```bash
# Clone repository
git clone https://github.com/Devgoodcode/ideal-ai.git
cd ideal-ai

# Install in development mode
pip install -e .

# Or build and install
pip install build
python -m build
pip install dist/ideal_ai-*.whl
```

## 🧪 Running Examples

Check the [`examples/`](https://github.com/Devgoodcode/ideal-ai/tree/main/examples) folder for comprehensive demos.

**Run in one click (recommended):**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Devgoodcode/ideal-ai/blob/main/examples/demo_ideal_universal_connector.ipynb)

**Or view the notebook on GitHub:**
[📓 demo_ideal_universal_connector.ipynb](https://github.com/Devgoodcode/ideal-ai/blob/main/examples/demo_ideal_universal_connector.ipynb)

**Or run locally after cloning this repo:**
```bash
git clone https://github.com/Devgoodcode/ideal-ai.git
cd ideal-ai
jupyter notebook examples/demo_ideal_universal_connector.ipynb
```

The demo notebook covers **13 comprehensive capabilities** in a structured, progressive order:

| Step | Feature | Description |
|------|---------|-------------|
| 0️⃣ | **Installation** | Quick setup via `pip install -U ideal-ai` |
| 1️⃣ | **Text Generation Loop** | Unified iteration over 15+ providers |
| 2️⃣ | **Vision/Multimodal** | Image analysis (Gemini, GPT-4o, Claude, Kimi, GLM, Qwen-VL) |
| 3️⃣ | **Image Generation** | Create art (DALL-E 3, Flux, Z-image, Qwen-Image) |
| 4️⃣ | **Audio Transcription** | STT with Infomaniak Whisper with auto-polling |
| 5️⃣ | **Speech Synthesis (TTS)** | Natural text-to-speech with OpenAI |
| 6️⃣ | **Video Generation** | Async video creation with Alibaba Wan  (auto-polling) |
| 7️⃣ | **Runtime Injection** | Register custom models/providers on the fly |
| 8️⃣ | **Custom Parsers** | Handle proprietary API response formats |
| 9️⃣ | **Conversational Memory** | Multi-turn chat history across providers |
| 🔟 | **AI Agents & Workflows** | Autonomous agents with **smolagents** + LangChain / LangGraph |
| 1️⃣1️⃣ | **Debugging Mode** | Inspect raw API payloads & responses |
| 1️⃣2️⃣ | **Interactive Testing Interface** | **Bonus**: All-in-one graphical dashboard for all modalities & agents |
| 1️⃣3️⃣ | **Summary** | Next steps & Acknowledgments |

## 🔑 Environment Variables

Create a `.env` file or set environment variables:

```bash
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=AI...
ANTHROPIC_API_KEY=sk-ant-...
ALIBABA_API_KEY=sk-...
INFOMANIAK_AI_TOKEN=...
INFOMANIAK_PRODUCT_ID=...
MISTRAL_API_KEY=...
XAI_API_KEY=...
XIAOMI_API_KEY=...
OPENROUTER_API_KEY=...
CHEAPER_INFERENCE_API_KEY=...
FREEAI_API_KEY=...
OLLAMA_URL=http://localhost:11434
```

## 🚀 Built-in Models (Extensible to Any Provider)

These models are pre-registered in `config.json` for immediate use.
**Remember:** You are not limited to this list! You can inject **any** new model or provider at runtime.

### Text Generation
- **OpenAI**: `gpt-4o-mini`, `gpt-4o`, `gpt-5`, `gpt-5.5`, `gpt-6.2-sol`
- **Google**: `gemini-2.5-flash`, `gemini-4-neon`
- **DeepSeek**: `V4-Pro`, `V4-Flash`
- **Infomaniak**: `apertus-70b`, `mixtral`
- **Anthropic**: `claude-haiku-4-5`, `claude-haiku-5-5`, `claude-sonnet-5-5`
- **Alibaba**: `qwen4-max`, `qwen-max`, `qwen-plus`, `qwen3.6-35b`
- **Ollama**: `llama3.2`, `qwen3:30b`, `deepseek-r1:8b`, `mistral-small`
- **Moonshot**: `kimi-k2.6`, `kimi-k3`, `kimi-k3.1-pro`
- **Zhipu AI**: `glm-4.7`, `glm-5.3`, `glm-5.4`
- **Baidu**: `ernie-4.0-8k`, `ernie-5.1`
- **Perplexity**: `sonar`
- **Hugging Face**: `gpt-oss-120b`
- **MiniMax**: `MiniMax-M3`
- **Mistral**: `mistral-small-2603`
- **xAI**: `grok-4-0709`, `grok-4.7`
- **Xiaomi**: `mimo-v2.6-flash`, `mimo-v2.6-pro`
- **OpenRouter**: `auto` (smart router), `google/gemma-4-31b-it:free`, `openai/gpt-4o-mini` — and 470+ more at runtime
- **Cheaper Inference**: `gpt-4o-mini`
- **FreeAI**: `auto/chat:free`, `auto/coding:free`, `auto/reasoning:free`

### Vision/Multimodal
- **OpenAI**: `gpt-4o-mini`, `gpt-4o`, `gpt-5.5`
- **Google**: `gemini-2.5-flash`, `gemini-4-neon`
- **Anthropic**: `claude-haiku-5-5`, `claude-sonnet-5-5`
- **Ollama**: `llama3.2-vision`, `llava`, `qwen3-vl:30b`, `gemma3`
- **Moonshot**: `kimi-k2.6`
- **Zhipu**: `glm-4.7`, `glm-5.3`, `glm-5.4`
- **Alibaba**: `qwen3.6-35b`
- **Xiaomi**: `mimo-v2.6-flash`, `mimo-v2.6-pro`

### Audio Transcription (STT)
- **Infomaniak**: `whisper`

### Speech Synthesis (TTS)
- **OpenAI**: `tts-1`

### Image Generation
- **OpenAI**: `gpt-image-2`
- **Infomaniak**: `flux-schnell`
- **Alibaba**: `qwen-image-3.0`
- **Ollama**: `flux2-klein:4b`, `flux2-klein:9b`, `z-image-turbo`

### Video Generation
- **Alibaba**: `wan2.1-t2v-turbo`, `wan2.2-t2v-plus`, `wan2.5-t2v-preview`

---

## 💸 Learning on a Budget

Ideal AI is built for a **test-cheap, port-later** workflow — perfect for students and classrooms:

1. **100% free**: run models locally with **Ollama** (`ollama:llama3.2`, `ollama:gemma3:12b`, image generation with `ollama:x/flux2-klein:4b`) — no key, no bill. Any other local server works too (**mlx-serve**, **vLLM**, **llama.cpp**, **LM Studio**) — see **Adding Custom Models at Runtime**.
2. **Near-free cloud**: small models cost almost nothing — `openai:gpt-4o-mini`, `google:gemini-2.5-flash`, `deepseek:v4-flash`, `xiaomi:mimo-v2.6-flash` — and truly **free models** via OpenRouter (`openrouter:nvidia/nemotron-3.5-lightning:free`, `openrouter:google/gemma-4-31b-it:free`).
3. **Port to big models later**: your code only changes the `model_id` — the call stays identical.

```python
# Learning: near-free model
response = connector.invoke("openai", "gpt-4o-mini", messages)

# Production: powerful model — same code, different name
response = connector.invoke("openai", "gpt-6.2-sol", messages)
```

## 🔁 Legacy Model Names (Backward Compatible)

Old model names keep working — they are **aliases** pointing to current models, so code written against earlier releases never breaks:

| Legacy name (still works) | Actual model used |
|---|---|
| `moonshot:kimi-k2.5`, `kimi-k2-0905-preview`, `moonshot-v1-8k-vision-preview` | `kimi-k2.6` |
| `xiaomi:mimo-v2.5` / `mimo-v2.5-pro` | `mimo-v2.6-flash` / `mimo-v2.6-pro` |
| `openai:gpt-3.5-turbo` / `openai:dall-e-3` | `gpt-4o-mini` / `gpt-image-2` |
| `alibaba:qwen-turbo` / `qwen-image-max` / `qwen3-max` | `qwen-flash` / `qwen-image-3.0` / `qwen-max` |
| `deepseek:v3` / `deepseek:r1` | `deepseek-v4-flash` / `deepseek-v4-pro` |
| `baidu:ernie-3.5` · `minimax:MiniMax-M2` | `ernie-4.0-8k` · `MiniMax-M3` |

## 🪵 Logging (silent by default)

The connector is **silent by default** — no surprise prints. Details go to the standard Python journal:

```python
import logging

logging.basicConfig(level=logging.INFO)   # image save/download confirmations
logging.basicConfig(level=logging.DEBUG)  # full technical detail
```

For raw payloads and API responses, use `debug=True` on any call (see Debugging below).

## 🩺 Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `No configuration found for 'x:y'` | The model is not in the catalog | Use a name from the lists above, or inject it with `custom_models` |
| HTTP `401` / `402` / `429` | **Account** problem at the provider (no credits, quota exceeded) | Recharge / check the provider's console — the connector is working |
| HTTP `404` + "model not found" | The model name was retired by the provider | Check the provider's `/models` list; legacy names above are aliased automatically |
| `invalid temperature` (or "deprecated") | Some models restrict `temperature` (Kimi = `1`, Claude 5.x = none) | Built-in cards already handle it; for custom cards set `"temperature": 1` or `null` |
| `Error in code parsing` (CodeAgent) | The model answers in prose instead of code blocks | Use a code-agent-friendly model for CodeAgent (gpt-4o, claude, kimi, deepseek) |
| `The selected size is invalid` (image gen) | Providers restrict image sizes (e.g. flux-schnell: `1024x1024`, `1792x1024`, `1024x1792`) | Use one of the accepted sizes |

---

## 📖 Documentation


For detailed API documentation, see:

- [GitHub Repository](https://github.com/Devgoodcode/ideal-ai)
- [Connector API](https://github.com/Devgoodcode/ideal-ai/blob/main/src/ideal_ai/connector.py) - Full method signatures with docstrings
- [Configuration Schema](https://github.com/Devgoodcode/ideal-ai/blob/main/src/ideal_ai/config.json) - Available families and models
- [Examples](https://github.com/Devgoodcode/ideal-ai/tree/main/examples) - Working code samples

## 🤝 Contributing

Contributions welcome! 

To add a new provider:

1. Add family configuration to `config.json` (or pass as `custom_families`)
2. Add model configurations using that family
3. Test with the demo notebook

No Python code changes needed for most additions!

## 📝 License

Apache License 2.0 - See [LICENSE](LICENSE) file for details.

## 👤 Author & Support

**Gilles Blanchet**
- 🛠️ Created by: [IA-Agence.ai](https://ia-agence.ai/ideal-ai-universal-llm-connector/) - *Enterprise AI Architecture & Custom Integration.*
- 🌐 Agency: [Idealcom.ch](https://idealcom.ch)
- 🐙 GitHub: [@Devgoodcode](https://github.com/Devgoodcode)
- 💼 LinkedIn: [Gilles Blanchet](https://www.linkedin.com/in/gilles-blanchet-566ab759/)

## 🙏 Acknowledgments

This project is a labor of love, built on the shoulders of giants. Special thanks to:

* **🤗 Hugging Face**: For the fantastic *Agents Course*. It inspired me to create this connector to easily apply their concepts using my own existing tools (like Ollama & Infomaniak) without the hassle of writing wrappers.
* **My AI Co-pilots & Mentors**:
    * **Microsoft Copilot**: For the architectural breakthroughs (Families & Invoke concepts) and our late-night debates.
    * **Perplexity**: For laying down the initial code foundation.
    * **Google Gemini**: For the massive refactoring, patience, and pedagogical support in improving the core logic.
    * **Kilo Code (Kimi & Claude)**: For the security testing, English translation, and PyPI publishing preparation.
* **The Model Providers**: Ollama, Alibaba, Moonshot, MiniMax, OpenAI, Perplexity, Hugging Face, DeepSeek, Google, Zhipu AI, Baidu, Apertus, Anthropic, LangChain and Infomaniak for their incredible technologies and platforms.
* **The Open Source Community**: For the endless passion and knowledge sharing.

Built with ❤️ and passion, inspired by the open source AI community's need for a truly universal, maintainable LLM interface.

*The adventure is just beginning...*

---

**One Connector to Rule Them All** 🧙‍♂️