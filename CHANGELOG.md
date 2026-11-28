# Changelog

All notable changes to **ideal-ai** are documented in this file.

## [Unreleased]

### Added

- 80 simulated tests (no API keys, no network) with pytest, a local pre-commit gate (a failing commit is refused), and a GitHub Actions CI workflow on Python 3.10 / 3.11 / 3.12.
- Legacy model names kept as **aliases** to their successors — existing code keeps working (backward compatible):
  - `moonshot:kimi-k2.5`, `moonshot:kimi-k2-0905-preview`, `moonshot:moonshot-v1-8k-vision-preview` → `kimi-k2.6`
  - `xiaomi:mimo-v2.5` → `mimo-v2.6-flash` (text + vision) · `xiaomi:mimo-v2.5-pro` → `mimo-v2.6-pro`
  - `baidu:ernie-3.5` → `ernie-4.0-8k` · `minimax:MiniMax-M2` → `MiniMax-M3` · `alibaba:qwen3-max` → `qwen-max`
- `CHANGELOG.md`, CI and Python-versions badges.

### Changed

- Silent by default: the former normal-mode print messages now go through the Python `logging` journal (image save/download confirmations at `info`, technical details at `debug`). `debug=True` output is unchanged.
- Provider models refreshed in `config.json` (verified live 2026-11-28): moonshot `kimi-k2.6` / `kimi-k3` / `latest`, xiaomi `mimo-v2.6-flash` / `mimo-v2.6-pro`, baidu `ernie-5.1`, minimax `MiniMax-M3`, alibaba `qwen-max`.
- Title and PyPI description: "Ideal AI - Universal Python LLM Connector".

### Fixed

- Model inheritance (`inherit_from`) now accepts full keys and passes the `families` map — alias-style cards (`moonshot:latest`, `anthropic:claude-haiku-4-5`) resolve correctly.
- Five payload formatters (OpenAI vision, Anthropic, Anthropic vision, TTS, Qwen) now honor `api_model_name`.
- Demo notebook: silenced an upstream cosmetic pygame warning on Google Colab.

## [0.3.2] - 2026-11

- Fixed Google Gemini SDK callers: method prefix, signature and key names.

## [0.3.1] - 2026-11

- DeepSeek V4, Qwen, Xiaomi, Mistral models; Chinese documentation.
