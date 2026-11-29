# Changelog

All notable changes to **ideal-ai** are documented in this file.

## [0.4.0] - 2026-11-29

### Added

- 100 simulated tests (no API keys, no network) with pytest, a local pre-commit gate (a failing commit is refused), and a GitHub Actions CI workflow on Python 3.10 / 3.11 / 3.12.
- **Current-generation model cards** (catalog refreshed against providers' official model lists, 2026-11-28): `google:gemini-4-neon`, `anthropic:claude-sonnet-5-5`, `anthropic:claude-haiku-5-5`, `moonshot:kimi-k3.1-pro`, `alibaba:qwen4-max`, `alibaba:qwen-image-3.0`, `zhipu:glm-5.3`, `zhipu:glm-5.4`, `openai:gpt-5.5`, `openai:gpt-6.2-sol`, `openai:gpt-image-2`, `xai:grok-4.7`.
- Legacy model names kept as **aliases** to their successors — existing code keeps working (backward compatible):
  - `moonshot:kimi-k2.5`, `moonshot:kimi-k2-0905-preview`, `moonshot:moonshot-v1-8k-vision-preview` → `kimi-k2.6`
  - `xiaomi:mimo-v2.5` → `mimo-v2.6-flash` (text + vision) · `xiaomi:mimo-v2.5-pro` → `mimo-v2.6-pro`
  - `baidu:ernie-3.5` → `ernie-4.0-8k` · `minimax:MiniMax-M2` → `MiniMax-M3` · `alibaba:qwen3-max` → `qwen-max`
  - `openai:gpt-3.5-turbo` → `gpt-4o-mini` · `openai:dall-e-3` → `gpt-image-2`
  - `alibaba:qwen-turbo` → `qwen-flash` · `alibaba:qwen-image-max` → `qwen-image-3.0`
  - `deepseek:v3` → `deepseek-v4-flash` · `deepseek:r1` → `deepseek-v4-pro`
- OpenRouter provider (`openrouter:auto`, `openrouter:google/gemma-4-31b-it:free`, `openrouter:openai/gpt-4o-mini`) and `openai:gpt-4o-mini` — budget-friendly learning path.
- `CHANGELOG.md`, CI and Python-versions badges.
- README (EN + 中文) refreshed as a student tutorial: current model lists, a "Learning on a Budget" section (free Ollama → near-free models → port to big models), the legacy-names alias table, a Logging section, and a Troubleshooting guide with real error messages.

### Changed

- Silent by default: the former normal-mode print messages now go through the Python `logging` journal (image save/download confirmations at `info`, technical details at `debug`). `debug=True` output is unchanged.
- Provider models refreshed in `config.json` (verified live 2026-11-28): moonshot `kimi-k2.6` / `kimi-k3` / `latest`, xiaomi `mimo-v2.6-flash` / `mimo-v2.6-pro`, baidu `ernie-5.1`, minimax `MiniMax-M3`, alibaba `qwen-max`.
- Title and PyPI description: "Ideal AI - Universal Python LLM Connector".

### Fixed

- Cards with a declared but missing API key no longer send `Bearer None` — the `Authorization` header is omitted (clearer errors, consistent with key-less local servers).
- Local servers without an API key now work: `openai_compatible` skips the `Authorization` header when no key is declared (mlx-serve, vLLM, llama.cpp, LM Studio — verified live on mlx-serve and vLLM).
- Model inheritance (`inherit_from`) now accepts full keys and passes the `families` map — alias-style cards (`moonshot:latest`, `anthropic:claude-haiku-4-5`) resolve correctly.
- Five payload formatters (OpenAI vision, Anthropic, Anthropic vision, TTS, Qwen) now honor `api_model_name`.
- Anthropic formatters omit `temperature` when the model card sets it to `null` (required by Claude 5.x, which reject the parameter).
- Image generation formatter omits `quality` / `response_format` when the model card sets them to `null` (required by `gpt-image-2`, which rejects both).
- Demo notebook: silenced an upstream cosmetic pygame warning on Google Colab.

## [0.3.2] - 2026-11

- Fixed Google Gemini SDK callers: method prefix, signature and key names.

## [0.3.1] - 2026-11

- DeepSeek V4, Qwen, Xiaomi, Mistral models; Chinese documentation.
