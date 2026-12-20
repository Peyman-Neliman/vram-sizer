# Changelog

All notable changes to `vram-sizer` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.2] - 2026-12-20

### Fixed
- GGUF weight rates no longer under-estimate model size: `q8_0`, `q6_k`, `q5_k_m`, `q4_k_m`, `q4_0`, `iq3_xs` and `q2_k` are now calibrated to published GGUF file sizes (previously 1–14% low, e.g. Llama-3.1-8B `q4_k_m` 4.42 GB vs 4.92 GB real), so `FITS` verdicts and `max_safe_context` are conservative.
- `q8_0` / `q4_0` KV-cache rates include llama.cpp block scales (34/32 and 18/32 bytes per element).
- `eval` and `matrix` warn on stderr when the requested context exceeds the model's trained maximum (`max_context`).

## [0.1.1] - 2026-12-20

### Added
- 3 additional open-weight model presets (`llama-3.2-3b`, `qwen-3-32b`, `deepseek-r1-distill-14b`), expanding bundled presets from 10 to 13.
- Strict `--json` schema stability tests for `eval`, `matrix`, and `presets` (`schema_version: "1.0"` contract verification).
- Expanded CLI edge-case validation tests covering invalid KV quantization, negative/zero context, batch size, VRAM limit, CUDA overhead, matrix step progressions, and malformed custom JSON files (all exiting cleanly with code `2`).

## [0.1.0] - 2026-12-20

### Added
- Zero-dependency local LLM VRAM, KV-cache, and safe context headroom CLI (`vram-sizer eval`, `matrix`, `presets`, `version`).
- Deterministic memory model covering model weights (`fp32`, `fp16`, `bf16`, `fp8`, `q8_0`, `q6_k`, `q5_k_m`, `q4_k_m`, `q4_0`, `iq3_xs`, `q2_k`), GQA/MHA KV-cache precision (`fp16`, `bf16`, `fp8`, `q8_0`, `q4_0`), batch size, and CUDA runtime overhead.
- Exact closed-form `max_safe_context` calculation and `--vram-limit` fit/headroom exit codes (`0` fits, `1` exceeds VRAM limit, `2` validation/operational error).
- 10 bundled open-weight model presets (`llama-3-8b`, `llama-3.3-70b`, `qwen-2.5-7b/14b/32b`, `deepseek-r1-distill-8b/32b`, `gemma-2-9b`, `mistral-7b`, `phi-4-14b`) plus custom JSON and HuggingFace `config.json` loading (UTF-8 BOM safe).
- Terminal table and schema-versioned `--json` output formats, Windows UTF-8 stream reconfiguration, home-path & secret redaction with canary tests, and hardened SHA-pinned CI/OIDC release workflows.
