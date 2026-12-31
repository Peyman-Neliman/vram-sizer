# Changelog

All notable changes to `vram-sizer` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-31

### Added
- Pure-stdlib GGUF v2/v3 binary header & tensor-descriptor reader (`--gguf FILE` and `-m path/to/model.gguf`) supporting little-endian & v3 big-endian files, bounded skipping (without loading them into RAM) of large metadata arrays (`tokenizer.ggml.tokens`/`scores`), exact on-disk weight bytes from GGML tensor block layouts, MoE/hybrid SSM metadata extraction, and `-w` what-if overrides.
- Supply-chain safety diagnostic `VS-W106`: inspects GGUF `tokenizer.chat_template` read-only in memory (never printing raw template text) and flags prompt-injection, shell-download-exec, or hidden Unicode Tag/Bidi markers.
- Multi-part GGUF split shard notice `VS-W108` (`split.count > 1`).
- New quantization formats calibrated to published file sizes: `mxfp4` (`0.5800`), `nvfp4` (`0.6690`), `iq4_xs` (`0.5580`), `iq3_xxs` (`0.4090`), and `iq2_xxs` (`0.3000`).
- Multi-GPU layer split planner (`--gpus 2x24` / `--gpus 16,12`) on `eval` and `matrix` with per-GPU CUDA overhead, per-GPU fit/headroom checks, and additive schema 1.1 `extensions.gpu_split[]`.
- Windows WDDM shared-VRAM spill warning `VS-W107` when fitting utilization exceeds `90%` (automatic on extended/GGUF/multi-GPU runs, opt-in via `--warn-shared-vram` on classic v0.1.x invocations so all 74 v0.1.2 golden tests stay byte-identical).

### Security & Hardening
- Policy P1 network-safe path resolution (`_paths.py`): blocks UNC (`\\server\share`), `\\wsl$\`, NT `GLOBALROOT`/MUP prefixes, mapped Windows remote drives (`GetDriveTypeW == 4`), and symlinks/junctions targeting network shares (`VS-E112`) with zero OS filesystem probes.
- Strict fail-closed GGUF sizing guards: `VS-E113` rejects partial/header-only GGUF files containing unknown tensor types under `-w gguf`, and `VS-E114` rejects `--vram-limit` fit checks on an individual split shard unless full-model `--params` and `-w` are supplied.
- Extended `redactor.py` to strip invisible Unicode Tags (`U+E0000-U+E007F`), Variation Selectors Supplement, and zero-width characters, redact assignment-embedded secrets in linear time, and exit silently with code `2` on closed pipes (`BrokenPipeError`).

## [0.2.0] - 2026-12-26

### Added
- `qwen-4-35b-a3b` preset (Qwen4-35B-A3B hybrid MoE), checked against the Hugging Face `config.json` at revision `a356675`: `num_experts_per_tok` 8, `num_key_value_heads` 2, `head_dim` 256, 10 of 40 attention layers.
- Hybrid-attention sizing: only attention layers count toward the KV-cache; linear-attention layers add a fixed f32 recurrent state per sequence. Read from HF `layer_types`, `full_attention_interval` and `linear_*` keys, or native `kv_layers`.
- MoE awareness: expert counts and routed-expert weights from presets and HF configs; `--cpu-moe` / `--n-cpu-moe N` move routed experts to system RAM (mirrors llama.cpp).
- `--parallel-slots N` with `--context-scope per-slot|total` for llama.cpp `-np`, `OLLAMA_NUM_PARALLEL` and vLLM `--max-num-seqs`; `--ngram-table host|gpu`; `presets --extended`.
- Warnings with stable IDs: `VS-W101` (`--params` looks like an active-parameter count), `VS-W102` (unusable layer metadata, sized conservatively), `VS-W103` (`--n-cpu-moe` clamped), `VS-W104` (`--params` includes the host-resident n-gram table), `VS-W105` (MLA not modelled).
- `-m` accepts a downloaded HF model folder and reads its `config.json`.
- JSON `schema_version: "1.1"` (1.0 plus an `extensions` object), emitted only when these features are used; every v0.1.x invocation still emits schema 1.0 byte for byte (golden test over 74 recorded v0.1.2 invocations).

### Changed
- HF configs with hybrid `layer_types` (Qwen3-Next, Qwen3.5/3.6, Qwen4) no longer over-count the KV-cache 4x.

### Fixed
- Multimodal HF configs that nest the text model under `text_config` (Gemma 3, Mistral 3, Qwen3.5/4) load instead of failing with "Field 'num_layers' must be a positive integer".
- A `.gguf` (or any huge file) passed to `-m` is rejected after reading at most 4 bytes, instead of being read whole into memory before the 5 MiB check.
- Deeply nested JSON, unreadable files, and finite-but-huge numbers (`--vram-limit 1e300`, 400-digit `-c`) exit `2` with a one-line error instead of a traceback with exit `1`; a last-resort guard does the same for any unexpected error (`VS-E109`).
- UTF-16 config files (Windows PowerShell 5.1 `>`) get a re-save hint.

### Security
- Home-path redaction now covers `\\wsl$\…\home\<user>`, `\\wsl.localhost\…`, `\\host\C$\Users\<user>`, `/mnt/c/Users/<user>`, user names with spaces, and the doubled backslashes of `repr()` paths in OS error messages.
- Model and display names from untrusted configs or file names are stripped of terminal control and bidi characters and secret-redacted before printing.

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
