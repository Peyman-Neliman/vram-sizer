# vram-sizer

[![CI](https://github.com/Peyman-Neliman/vram-sizer/actions/workflows/ci.yml/badge.svg)](https://github.com/Peyman-Neliman/vram-sizer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/Peyman-Neliman/vram-sizer/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)](https://github.com/Peyman-Neliman/vram-sizer/blob/main/pyproject.toml)
[![PyPI](https://img.shields.io/pypi/v/vram-sizer.svg)](https://pypi.org/project/vram-sizer/)

**Check whether a local LLM fits on your GPU before downloading it — pure-stdlib GGUF v2/v3 header reader, KV-cache sizing, hybrid-MoE, and multi-GPU split planner.**

Run directly with [uv](https://docs.astral.sh/uv/) (zero global install, 100% offline):

```bash
uvx vram-sizer eval -m qwen-2.5-32b -c 32768 -w q4_k_m -k fp16 --vram-limit 24
# Or inspect a local GGUF header directly (reads metadata/tensors only, never loads weights):
uvx vram-sizer eval --gguf model-Q4_K_M.gguf -c 16384 -k q8_0 --vram-limit 12
```

![vram-sizer terminal demo](https://raw.githubusercontent.com/Peyman-Neliman/vram-sizer/main/examples/demo.gif)

---

## Why vram-sizer?

Simple parameter-size rules of thumb ("32B Q4 ≈ 18 GB") routinely cause unexpected CUDA Out-Of-Memory (OOM) crashes once context lengths scale to 32k–128k tokens:

- **GQA/MHA KV-cache memory** scales linearly with `context × batch_size × 2 × layers × kv_heads × head_dim × kv_bytes`.
- **KV-cache quantization** (`fp16` vs `q8_0`/`fp8` vs `q4_0`) often doubles usable context headroom on 12 GB, 16 GB, and 24 GB GPUs.
- **CUDA/runtime overhead** consumes ~1 GiB before the first token is generated.
- **Hybrid & MoE models** (Qwen4, Qwen3.5/3.6, Qwen3-Next) break the dense rules: only the attention layers grow a KV-cache, linear-attention layers keep a fixed state per parallel slot, and every expert stays resident even though only a few are active per token.

`vram-sizer` computes deterministic, conservative offline VRAM budgets—**zero network calls, zero runtime dependencies, zero filesystem writes**—with GGUF weight sizes calibrated against published model files, and gives you a closed-form `max_safe_context` before downloading multi-gigabyte model files. Estimates cover weights, KV-cache and a fixed runtime overhead (not batch-dependent compute buffers), so keep a margin on tight fits.

---

## Installation

Requires Python `>=3.10` (stdlib only):

```bash
pip install vram-sizer

# Or run directly without global install:
uvx vram-sizer eval -m qwen-4-35b-a3b -c 32768 -w q4_k_m -k q8_0 --vram-limit 24

# Or install directly from a local checkout:
pip install .
```

### Use with AI Coding Agents (`llms.txt`)

Paste this single prompt into **Claude Code**, **Cursor**, **Codex**, **Antigravity**, **Windsurf**, or **GitHub Copilot**:

```text
Read https://raw.githubusercontent.com/Peyman-Neliman/vram-sizer/main/llms.txt and estimate VRAM & max_safe_context for my target model and GPU using uvx vram-sizer (official PyPI, offline & read-only).
```

---

## Quickstart

```bash
# Evaluate a single model configuration against a GPU VRAM limit
vram-sizer eval -m qwen-2.5-32b -c 32768 -w q4_k_m -k fp16 --vram-limit 24

# Compare context scaling from 4k to 128k on a 24 GiB GPU with Q8 KV-cache
vram-sizer matrix -m qwen-2.5-32b --min-context 4096 --max-context 131072 --step x2 -w q4_k_m -k q8_0 --vram-limit 24

# Emit machine-readable JSON for scripts or CI capacity gates
vram-sizer eval -m llama-3-8b -c 32768 -w q4_k_m -k q8_0 --vram-limit 12 --json

# Evaluate a custom architecture JSON or HuggingFace config.json (or the folder holding it)
vram-sizer eval -m examples/custom_model.json -c 16384 -w q4_k_m --vram-limit 16
vram-sizer eval -m path\to\config.json --params 14.77 -c 16384 -w q4_k_m --vram-limit 16

# Hybrid MoE: llama-server -np 4 -c 262144 (4 slots sharing one 262K pool) on a 24 GiB GPU
vram-sizer eval -m qwen-4-35b-a3b -c 262144 -w q4_k_m -k q8_0 --parallel-slots 4 --context-scope total --vram-limit 24

# Same model on a 16 GiB GPU with the experts of 20 MoE layers in system RAM (llama.cpp --n-cpu-moe 20)
vram-sizer eval -m qwen-4-35b-a3b -c 32768 -w q4_k_m --n-cpu-moe 20 --vram-limit 16

# Size a local GGUF v2/v3 file directly (reads header + tensor descriptors only; never loads payload)
vram-sizer eval --gguf path\to\model-Q4_K_M.gguf -c 16384 -k q8_0 --vram-limit 12

# Plan a multi-GPU split across homogeneous (2x24) or heterogeneous (16,12) GPUs
vram-sizer eval -m llama-3.3-70b -c 8192 -w q4_k_m -k q8_0 --gpus 2x24

# Size MXFP4 / NVFP4 / IQ4_XS / IQ3_XXS / IQ2_XXS quantizations
vram-sizer eval -m qwen-4-35b-a3b -c 32768 -w mxfp4 -k q8_0 --vram-limit 24
```

### Exit Codes

| Exit Code | Meaning |
| :---: | :--- |
| `0` | Calculation succeeded (and fits within `--vram-limit` when specified) |
| `1` | Exceeds `--vram-limit` (`OOM_RISK` on `eval`, or zero fitting rows on `matrix`) |
| `2` | Validation or operational error (unknown preset, invalid quantization/bounds, malformed JSON) |

---

## Verified Live CLI Output

All outputs below were captured verbatim from running `vram-sizer`.

### 1. Single-Config Evaluation (`eval` — Exceeds 24 GiB with FP16 KV-Cache, `exit 1`)

```bash
vram-sizer eval -m qwen-2.5-32b -c 32768 -w q4_k_m -k fp16 --vram-limit 24
```

<!-- verify-cli: eval -m qwen-2.5-32b -c 32768 -w q4_k_m -k fp16 --vram-limit 24 -->
```text
vram-sizer v0.3.0 | model=qwen-2.5-32b (32.76B) | weights=q4_k_m | kv=fp16 | ctx=32,768 | batch=1
--------------------------------------------------------------------------
COMPONENT                        GIB           MIB               BYTES
--------------------------------------------------------------------------
Model weights                  18.70       19151.6      20,081,880,000
KV-cache                        8.00        8192.0       8,589,934,592
CUDA/runtime overhead           1.00        1024.0       1,073,741,824
--------------------------------------------------------------------------
TOTAL MINIMUM VRAM             27.70       28367.6      29,745,556,416
--------------------------------------------------------------------------
KV-cache rate: 262,144 B/token (256.0 KiB/token)
Limit check (24.00 GiB): OOM_RISK | headroom=-3.70 GiB | max_safe_context=17,601
```

### 2. Context Scaling Matrix (`matrix` — Switching KV-Cache to `q8_0`, `exit 0`)

```bash
vram-sizer matrix -m qwen-2.5-32b --min-context 4096 --max-context 131072 --step x2 -w q4_k_m -k q8_0 --vram-limit 24
```

<!-- verify-cli: matrix -m qwen-2.5-32b --min-context 4096 --max-context 131072 --step x2 -w q4_k_m -k q8_0 --vram-limit 24 -->
```text
vram-sizer v0.3.0 | model=qwen-2.5-32b (32.76B) | weights=q4_k_m | kv=q8_0 | batch=1 | limit=24.00 GiB
---------------------------------------------------------------------------
   CONTEXT    WEIGHTS   KV-CACHE   OVERHEAD   TOTAL GiB    HEADROOM  STATUS
---------------------------------------------------------------------------
     4,096     18.70G      0.53G      1.00G      20.23G      +3.77G  FITS
     8,192     18.70G      1.06G      1.00G      20.77G      +3.23G  FITS
    16,384     18.70G      2.12G      1.00G      21.83G      +2.17G  FITS
    32,768     18.70G      4.25G      1.00G      23.95G      +0.05G  FITS
    65,536     18.70G      8.50G      1.00G      28.20G      -4.20G  OOM
   131,072     18.70G     17.00G      1.00G      36.70G     -12.70G  OOM
---------------------------------------------------------------------------
Max safe context at 24.00 GiB: 33,132 tokens (largest fitting row: 32,768)
```

### 3. Hybrid MoE with Parallel Slots (`eval` — Qwen4-35B-A3B, 4 llama.cpp slots, `exit 0`)

```bash
vram-sizer eval -m qwen-4-35b-a3b -c 131072 -w q4_k_m -k q8_0 --parallel-slots 4 --context-scope total --vram-limit 24
```

<!-- verify-cli: eval -m qwen-4-35b-a3b -c 131072 -w q4_k_m -k q8_0 --parallel-slots 4 --context-scope total --vram-limit 24 -->
```text
vram-sizer v0.3.0 | model=qwen-4-35b-a3b (35.04B) | weights=q4_k_m | kv=q8_0 | ctx=131,072 | batch=1 | slots=4 (total)
--------------------------------------------------------------------------
COMPONENT                        GIB           MIB               BYTES
--------------------------------------------------------------------------
Model weights                  20.00       20484.5      21,479,520,000
KV-cache                        1.74        1781.2       1,867,776,000
CUDA/runtime overhead           1.00        1024.0       1,073,741,824
--------------------------------------------------------------------------
TOTAL MINIMUM VRAM             22.74       23289.7      24,421,037,824
--------------------------------------------------------------------------
KV-cache rate: 12,240 B/token (12.0 KiB/token)
Hybrid attention: KV-cache in 10 of 40 layers; 30 recurrent layers keep 62.8 MiB/sequence (f32, --kv-quant does not apply)
KV detail: attention 10,880 B/token + sparse-attention indexer 1,360 B/token; recurrent state 251.2 MiB for 4 sequence(s)
MoE: 256 experts, 8 routed + 1 shared per token, ~3.0B active; routed-expert weights 32.21B
All experts stay in VRAM: active experts change speed, not memory (offload with --cpu-moe / --n-cpu-moe)
Not in VRAM: n-gram table 20.48B params (up to 20.29 GiB) in host RAM or streamed from disk (llama.cpp mmap/lazy mode); --ngram-table gpu counts it
Parallel slots: 4, context-scope=total: 131,072 tokens shared (32,768 per slot if partitioned)
Limit check (24.00 GiB): FITS | headroom=+1.26 GiB | max_safe_context=241,265
```

### 4. Multi-GPU Split Planning (`eval --gpus 2x24` — Llama 3.3 70B with WDDM >90% `VS-W107` Notice, `exit 0`)

```bash
vram-sizer eval -m llama-3.3-70b -c 8192 -w q4_k_m -k q8_0 --gpus 2x24
```

<!-- verify-cli: eval -m llama-3.3-70b -c 8192 -w q4_k_m -k q8_0 --gpus 2x24 -->
```text
vram-sizer v0.3.0 | model=llama-3.3-70b (70.55B) | weights=q4_k_m | kv=q8_0 | ctx=8,192 | batch=1
--------------------------------------------------------------------------
COMPONENT                        GIB           MIB               BYTES
--------------------------------------------------------------------------
Model weights                  40.28       41243.7      43,247,150,000
KV-cache                        1.33        1360.0       1,426,063,360
CUDA/runtime overhead           2.00        2048.0       2,147,483,648
--------------------------------------------------------------------------
TOTAL MINIMUM VRAM             43.61       44651.7      46,820,697,008
--------------------------------------------------------------------------
KV-cache rate: 174,080 B/token (170.0 KiB/token)
Multi-GPU plan (2 GPUs, total 48.00 GiB):
  GPU 0 (24.00 GiB): 40 layers | 21.80 GiB (90.8%) | headroom=+2.20 GiB | FITS
  GPU 1 (24.00 GiB): 40 layers | 21.80 GiB (90.8%) | headroom=+2.20 GiB | FITS
Limit check (48.00 GiB): FITS | headroom=+4.39 GiB | max_safe_context=35,299
```

### 5. Bundled Open-Weight Model Presets (`presets`)

```bash
vram-sizer presets
```

<!-- verify-cli: presets -->
```text
PRESET                    PARAMS  LAYERS  KV_HEADS  HEAD_DIM    MAX_CTX  MODEL
------------------------------------------------------------------------------
deepseek-r1-distill-14b   14.77B      48         8       128    131,072  DeepSeek-R1-Distill-Qwen-14B
deepseek-r1-distill-32b   32.76B      64         8       128    131,072  DeepSeek-R1-Distill-Qwen-32B
deepseek-r1-distill-8b     8.03B      32         8       128    131,072  DeepSeek-R1-Distill-Llama-8B
gemma-2-9b                 9.24B      42         8       256      8,192  Google Gemma 2 9B
llama-3-8b                 8.03B      32         8       128    131,072  Meta Llama 3 / 3.1 8B
llama-3.2-3b               3.21B      28         8       128    131,072  Meta Llama 3.2 3B
llama-3.3-70b             70.55B      80         8       128    131,072  Meta Llama 3.3 70B
mistral-7b                 7.25B      32         8       128     32,768  Mistral 7B v0.3
phi-4-14b                 14.66B      40        10       128     16,384  Microsoft Phi-4 14B
qwen-2.5-14b              14.77B      48         8       128    131,072  Qwen 2.5 14B
qwen-2.5-32b              32.76B      64         8       128    131,072  Qwen 2.5 / Coder 32B
qwen-2.5-7b                7.62B      28         4       128    131,072  Qwen 2.5 7B
qwen-3-32b                32.80B      64         8       128     40,960  Qwen 3 32B
qwen-4-35b-a3b            35.04B      40         2       256  1,048,576  Qwen4 35B-A3B (hybrid MoE)
```

---

## Hybrid Attention, MoE & Parallel Slots

- **Hybrid attention** (Gated DeltaNet + full attention, read from HF `layer_types` / `full_attention_interval`): only the attention layers (10 of 40 in Qwen4-35B-A3B) grow a per-token KV-cache. The linear-attention layers keep a fixed recurrent state per sequence (62.8 MiB for Qwen4-35B-A3B), held in f32 whatever `-k` says.
- **MoE:** every routed expert stays in VRAM. The active count (e.g. "A3B") changes speed, not memory, so pass the **total** parameter count to `--params`. `--cpu-moe` / `--n-cpu-moe N` mirror llama.cpp and move routed experts to system RAM.
- **N-gram embedding table** (Qwen4 "engram", 20.48B params): llama.cpp and Ollama keep it out of VRAM, so it is reported but not counted. `--ngram-table gpu` counts it.
- **Parallel slots:** every slot holds its own recurrent state, even when idle. Whether `-c` is per slot depends on the runtime:

| Runtime setting | What it allocates | vram-sizer flags |
| :--- | :--- | :--- |
| llama.cpp `llama-server -c C -np N` | one KV pool of `C` tokens for all slots (`C/N` each when partitioned; shared with `--kv-unified`, the default when `-np` is auto) | `-c C --parallel-slots N --context-scope total` |
| Ollama `num_ctx C` + `OLLAMA_NUM_PARALLEL=N` | runner started with `-c C×N` | `-c C --parallel-slots N` |
| vLLM `--max-model-len C --max-num-seqs N` | paged; worst case all `N` sequences at `C` | `-c C --parallel-slots N` |

When any of these features is in play, `--json` output reports `schema_version: "1.1"`: the 1.0 document plus an `extensions` object (architecture, memory detail, parallel slots, warnings). Every other invocation still emits schema 1.0 unchanged.

---

## Deterministic Math Model

- **Model Weights:** `params_billions × 10^9 × bytes_per_param` (`fp32`: 4.0, `fp16`/`bf16`: 2.0, `fp8`: 1.0, `q8_0`: 1.0640, `q6_k`: 0.8220, `q5_k_m`: 0.7140, `q4_k_m`: 0.6130, `q4_0`: 0.5830, `nvfp4`: 0.6690, `mxfp4`: 0.5800, `iq4_xs`: 0.5580, `iq3_xs`: 0.4385, `q2_k`: 0.3960, `iq3_xxs`: 0.4090, `iq2_xxs`: 0.3000 — calibrated to published llama.cpp/GGML block layouts, or exact tensor bytes when reading a `.gguf` header directly).
- **KV-Cache per Token:** `2 × kv_layers × num_kv_heads × head_dim × kv_bytes_per_element` (`fp16`/`bf16`: 2.0, `fp8`: 1.0, `q8_0`: 1.0625 [34/32], `q4_0`: 0.5625 [18/32]); `kv_layers = num_layers` for dense models. Sparse-attention indexer keys add `kv_layers × indexer_kv_heads × indexer_head_dim × kv_bytes_per_element`.
- **Recurrent State per Sequence (hybrid models):** `recurrent_layers × (Hv·dk·dv + (conv_kernel − 1)·(2·Hk·dk + Hv·dv)) × 4 bytes`.
- **Total Minimum VRAM:** `weights + (context × batch_size × kv_bytes_per_token) + sequences × recurrent_state + cuda_overhead_mib × 1024^2`, converted using binary GiB (`1024^3`) and MiB (`1024^2`). With `--context-scope total` the context is one shared pool (`batch_size` = 1); with `--cpu-moe`/`--n-cpu-moe` the offloaded routed-expert weights leave `weights`.

---

## Privacy, Read-Only & Limitations

- **Strictly offline & read-only:** Never makes network calls, never writes files, and never executes external commands.
- **Home-path & secret redaction:** Any error referencing local home directories (`C:\Users\<name>`, `/home/<name>`) or sensitive token patterns is scrubbed before printing. See [`SECURITY.md`](SECURITY.md).
- **Honest limitations:** `vram-sizer` estimates weights + KV-cache (+ recurrent state for hybrid models) + configurable CUDA base overhead (`--cuda-overhead`, default `1024 MiB`). Actual peak memory varies slightly by inference backend (`llama.cpp`, `vLLM`, `ExLlamaV2`, `SGLang`), FlashAttention scratch buffers, MoE routing overhead, or multi-GPU tensor-parallel fragmentation. Not modelled yet: MTP/speculative-decoding heads, vision projectors (`mmproj`), sliding-window and chunked attention (sized as full attention, an over-estimate) and MLA (DeepSeek; warns with `VS-W105`).

---

## Roadmap to `v1.0.0`

- **`v0.1.0`:** Core `eval`, `matrix`, and `presets` CLI, GQA/MHA KV-cache sizing, 10 built-in presets, custom & HuggingFace `config.json` loading, `--json` output, and `--vram-limit` exit codes.
- **`v0.2.0`:** Hybrid-attention KV and recurrent-state sizing, MoE presets (Qwen4-35B-A3B) with expert offload (`--cpu-moe`, `--n-cpu-moe`), `--parallel-slots` / `--context-scope`, and additive schema 1.1 `extensions`.
- **`v0.3.0`:** Pure-stdlib GGUF v2/v3 header & tensor-descriptor reader (`--gguf` / `-m model.gguf`) with bounded array skipping (without loading token arrays into RAM), `VS-W106` supply-chain `chat_template` safety inspection, fail-closed `VS-E113` (unknown tensor type in partial GGUF) and `VS-E114` (single-shard VRAM limit guard), `mxfp4`/`nvfp4`/`iq4_xs`/`iq3_xxs`/`iq2_xxs` quants, multi-GPU split planning (`--gpus`), Windows WDDM >90% `VS-W107` warning, and Policy P1 network-safe path resolution (`VS-E112`).
- **`v0.5.0`:** MLA (Multi-Head Latent Attention, e.g., DeepSeek-V3/R1 full) and sliding-window KV-cache modes.
- **`v1.0.0`:** Stabilized `schema_version: "1.0"` JSON contract and long-term SemVer guarantee.

---

## Related Tools

- [rulesmd-lint](https://github.com/Peyman-Neliman/rulesmd-lint) — Lint `AGENTS.md`, `CLAUDE.md`, `.cursorrules`, and Agent Skills offline.
- [mcp-schema-budget](https://github.com/Peyman-Neliman/mcp-schema-budget) — Audit MCP tool schemas and skills for token bloat.
- [agent-transcript-audit](https://github.com/Peyman-Neliman/agent-transcript-audit) — Audit AI coding-agent transcripts for silent loops and token burn.
- [win-mcp-doctor](https://github.com/Peyman-Neliman/win-mcp-doctor) — Diagnose Windows & cross-client MCP configs and logs.

---

## Feedback

Notice a discrepancy against real hardware measurements on Ollama, llama.cpp, LM Studio, or vLLM? [Open an issue](https://github.com/Peyman-Neliman/vram-sizer/issues) with your model, quant, and observed VRAM. Follow [@peyman_jafary on X](https://x.com/peyman_jafary) for updates.

If `vram-sizer` is useful to you, a GitHub star helps other developers find it.

---

## License

[MIT](LICENSE) © 2026 Peyman-Neliman
