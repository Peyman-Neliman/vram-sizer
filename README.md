# vram-sizer

[![CI](https://github.com/Peyman-Neliman/vram-sizer/actions/workflows/ci.yml/badge.svg)](https://github.com/Peyman-Neliman/vram-sizer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/Peyman-Neliman/vram-sizer/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)](https://github.com/Peyman-Neliman/vram-sizer/blob/main/pyproject.toml)

**Deterministic, zero-dependency CLI for estimating local LLM VRAM, KV-cache growth, and safe context headroom (GGUF/FP16/Q8/Q4).**

![vram-sizer terminal demo](https://raw.githubusercontent.com/Peyman-Neliman/vram-sizer/main/examples/demo.gif)

---

## Why vram-sizer?

Simple parameter-size rules of thumb ("32B Q4 ≈ 18 GB") routinely cause unexpected CUDA Out-Of-Memory (OOM) crashes once context lengths scale to 32k–128k tokens:

- **GQA/MHA KV-cache memory** scales linearly with `context × batch_size × 2 × layers × kv_heads × head_dim × kv_bytes`.
- **KV-cache quantization** (`fp16` vs `q8_0`/`fp8` vs `q4_0`) often doubles usable context headroom on 12 GB, 16 GB, and 24 GB GPUs.
- **CUDA/runtime overhead** consumes ~1 GiB before the first token is generated.

`vram-sizer` computes deterministic, conservative offline VRAM budgets—**zero network calls, zero runtime dependencies, zero filesystem writes**—with GGUF weight sizes calibrated against published model files, and gives you a closed-form `max_safe_context` before downloading multi-gigabyte model files. Estimates cover weights, KV-cache and a fixed runtime overhead (not batch-dependent compute buffers), so keep a margin on tight fits.

---

## Installation

Requires Python `>=3.10` (stdlib only):

```powershell
pip install vram-sizer

# Or install directly from a local checkout:
pip install .
```

---

## Quickstart

```powershell
# Evaluate a single model configuration against a GPU VRAM limit
vram-sizer eval -m qwen-2.5-32b -c 32768 -w q4_k_m -k fp16 --vram-limit 24

# Compare context scaling from 4k to 128k on a 24 GiB GPU with Q8 KV-cache
vram-sizer matrix -m qwen-2.5-32b --min-context 4096 --max-context 131072 --step x2 -w q4_k_m -k q8_0 --vram-limit 24

# Emit machine-readable JSON for scripts or CI capacity gates
vram-sizer eval -m llama-3-8b -c 32768 -w q4_k_m -k q8_0 --vram-limit 12 --json

# Evaluate a custom architecture JSON or HuggingFace config.json
vram-sizer eval -m examples/custom_model.json -c 16384 -w q4_k_m --vram-limit 16
vram-sizer eval -m path\to\config.json --params 14.77 -c 16384 -w q4_k_m --vram-limit 16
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

```powershell
vram-sizer eval -m qwen-2.5-32b -c 32768 -w q4_k_m -k fp16 --vram-limit 24
```

<!-- verify-cli: eval -m qwen-2.5-32b -c 32768 -w q4_k_m -k fp16 --vram-limit 24 -->
```text
vram-sizer v0.1.2 | model=qwen-2.5-32b (32.76B) | weights=q4_k_m | kv=fp16 | ctx=32,768 | batch=1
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

```powershell
vram-sizer matrix -m qwen-2.5-32b --min-context 4096 --max-context 131072 --step x2 -w q4_k_m -k q8_0 --vram-limit 24
```

<!-- verify-cli: matrix -m qwen-2.5-32b --min-context 4096 --max-context 131072 --step x2 -w q4_k_m -k q8_0 --vram-limit 24 -->
```text
vram-sizer v0.1.2 | model=qwen-2.5-32b (32.76B) | weights=q4_k_m | kv=q8_0 | batch=1 | limit=24.00 GiB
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

### 3. Bundled Open-Weight Model Presets (`presets`)

```powershell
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
```

---

## Deterministic Math Model

- **Model Weights:** `params_billions × 10^9 × bytes_per_param` (`fp32`: 4.0, `fp16`/`bf16`: 2.0, `fp8`: 1.0, `q8_0`: 1.0640, `q6_k`: 0.8220, `q5_k_m`: 0.7140, `q4_k_m`: 0.6130, `q4_0`: 0.5830, `iq3_xs`: 0.4385, `q2_k`: 0.3960 — GGUF rates calibrated to published llama.cpp model files).
- **KV-Cache per Token:** `2 × num_layers × num_kv_heads × head_dim × kv_bytes_per_element` (`fp16`/`bf16`: 2.0, `fp8`: 1.0, `q8_0`: 1.0625 [34/32], `q4_0`: 0.5625 [18/32]).
- **Total Minimum VRAM:** `weights + (context × batch_size × kv_bytes_per_token) + cuda_overhead_mib × 1024^2`, converted using binary GiB (`1024^3`) and MiB (`1024^2`).

---

## Privacy, Read-Only & Limitations

- **Strictly offline & read-only:** Never makes network calls, never writes files, and never executes external commands.
- **Home-path & secret redaction:** Any error referencing local home directories (`C:\Users\<name>`, `/home/<name>`) or sensitive token patterns is scrubbed before printing. See [`SECURITY.md`](SECURITY.md).
- **Honest limitations:** `vram-sizer` estimates dense transformer weights + KV-cache + configurable CUDA base overhead (`--cuda-overhead`, default `1024 MiB`). Actual peak memory varies slightly by inference backend (`llama.cpp`, `vLLM`, `ExLlamaV2`, `SGLang`), FlashAttention scratch buffers, MoE routing overhead, or multi-GPU tensor-parallel fragmentation.

---

## Roadmap to `v1.0.0`

- **`v0.1.0`:** Core `eval`, `matrix`, and `presets` CLI, GQA/MHA KV-cache sizing, 10 built-in presets, custom & HuggingFace `config.json` loading, `--json` output, and `--vram-limit` exit codes.
- **`v0.2.0`:** Direct GGUF binary header metadata reader (read-only header parsing without loading model tensors) and multi-GPU tensor-parallel split planning (`--gpus`).
- **`v0.5.0`:** MoE active/total parameter sizing and MLA (Multi-Head Latent Attention, e.g., DeepSeek-V3/R1 full) KV-cache mode.
- **`v1.0.0`:** Stabilized `schema_version: "1.0"` JSON contract and long-term SemVer guarantee.

---

## License

[MIT](LICENSE) © 2026 Peyman-Neliman
