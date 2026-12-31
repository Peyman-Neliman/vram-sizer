"""Deterministic VRAM, KV-cache, and safe-context calculation engine."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Sequence
from importlib import resources
from pathlib import Path
from typing import Any, TypeVar

from vram_sizer._paths import is_network_path, safe_resolve
from vram_sizer.gguf import GGUF_MAGIC, load_gguf_architecture
from vram_sizer.models import (
    GIB,
    MIB,
    Diagnostic,
    GpuSplit,
    HybridLayout,
    MatrixRow,
    ModelArchitecture,
    MoESpec,
    ValidationError,
    VramBreakdown,
)
from vram_sizer.redactor import redact_path, sanitize_label

MAX_CONFIG_BYTES = 5 * 1024 * 1024  # 5 MiB safety cap
MAX_MATRIX_STEPS = 256
# Sanity ceilings far above any real model or GPU. Without them, finite-but-huge inputs
# (`--vram-limit 1e300`, `-c` with 400 digits, `"params_billions": 1e300`) overflow float
# conversion and crash with a traceback and exit code 1 instead of a clean exit 2.
MAX_ARCH_INT = 1 << 24  # layers, heads, head_dim, hidden_size
MAX_CONTEXT_TOKENS = 1 << 40
MAX_BATCH_SIZE = 1 << 20
MAX_PARAMS_BILLIONS = 1_000_000.0
MAX_OVERHEAD_MIB = float(1 << 30)
MAX_VRAM_LIMIT_GIB = float(1 << 30)
MAX_GPU_COUNT = 64
WDDM_SHARED_VRAM_THRESHOLD = 0.90
_UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")

# llama.cpp keeps the Gated DeltaNet / SSM state (its R and S caches) in f32, whatever
# --kv-quant says; vLLM uses `mamba_ssm_dtype` (float32 for Qwen3.5/4).
RECURRENT_STATE_BYTES = 4
LINEAR_ATTENTION = "linear_attention"
# Counted as full attention. Sliding/chunked windows are bounded in reality, so this
# over-estimates, which matches v0.1.x behaviour for those models.
ATTENTION_LAYER_TYPES = frozenset(
    {"full_attention", "attention", "sliding_attention", "chunked_attention"}
)
LINEAR_DIM_KEYS = (
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_conv_kernel_dim",
)
CONTEXT_SCOPES = ("per-slot", "total")
NGRAM_PLACEMENTS = ("host", "gpu")
# Keys that only exist in native v0.2.0 JSON. When one is present the user asked for the
# new model explicitly, so bad values are errors; malformed metadata in plain HF configs
# (which v0.1.x accepted) only downgrades to a VS-W102 warning and v0.1.x sizing.
NATIVE_HYBRID_KEYS = ("kv_layers", "recurrent_state_bytes_per_seq")
NATIVE_MOE_KEYS = ("moe_layers", "expert_params_billions", "active_params_billions")
NATIVE_HOST_KEYS = ("host_params_billions",)

_T = TypeVar("_T")

# Effective bytes per parameter for llama.cpp/GGUF weight types, calibrated to
# published GGUF file sizes (whole file / parameter count) so that estimates err
# high, never low: an under-estimate turns into a "FITS" verdict that OOMs.
#
# Reference files (bartowski quantizations):
#   Llama-3.1-8B-Instruct (8.03B): Q8_0 8.54 GB, Q6_K 6.60 GB, Q5_K_M 5.73 GB,
#     Q4_K_M 4,920,739,168 B, Q4_0 4.68 GB, IQ3_XS 3.52 GB (Llama-3-8B), Q2_K 3.18 GB
#   Qwen2.5-32B-Instruct (32.76B): Q6_K 26.89 GB, Q5_K_M 23.26 GB, Q4_K_M 19.85 GB,
#     Q4_0 18.71 GB, Q2_K 12.3 GB
#   Llama-3-8B-Instruct (8.03B): IQ4_XS 4.45-4.48 GB, IQ3_XXS 3.27 GB, IQ2_XXS 2.40 GB
#   gpt-oss-20b (20.9B): MXFP4 GGUF 12.1 GB
#   Qwen3.6-35B-A3B (35B): NVFP4 21.9-23.4 GB. Embeddings and output stay BF16 in NVFP4
#     checkpoints, so small dense models are larger still (Llama-3.1-8B: 6.03 GB, 0.75).
# Every rate is >= its block-format floor (Q8_0 34 B/32 w, Q4_0 18 B/32 w,
# Q6_K 210 B/256 w, Q5_K 176 B/256 w, Q4_K 144 B/256 w, Q2_K 84 B/256 w, NVFP4 36 B/64 w,
# MXFP4 17 B/32 w, IQ4_XS 136 B/256 w, IQ3_XXS 98 B/256 w, IQ2_XXS 66 B/256 w); "_M" mixes
# and embedding/output tensors kept at a higher precision push real files above those floors.
WEIGHT_BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "q8_0": 1.0640,
    "q6_k": 0.8220,
    "q5_k_m": 0.7140,
    "q4_k_m": 0.6130,
    "q4_0": 0.5830,
    "nvfp4": 0.6690,
    "mxfp4": 0.5800,
    "iq4_xs": 0.5580,
    "iq3_xs": 0.4385,
    "q2_k": 0.3960,
    "iq3_xxs": 0.4090,
    "iq2_xxs": 0.3000,
}

# llama.cpp KV-cache types also carry block scales.
KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}


def _load_presets_raw() -> dict[str, dict[str, Any]]:
    data_text = resources.files("vram_sizer").joinpath("presets.json").read_text(encoding="utf-8")
    parsed = json.loads(data_text)
    if not isinstance(parsed, dict):
        raise ValidationError("Bundled presets.json is malformed.")
    return {str(k): dict(v) for k, v in parsed.items() if isinstance(v, dict)}


def _validate_positive_int(name: str, value: Any, *, maximum: int = MAX_ARCH_INT) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValidationError(f"Field '{name}' must be a positive integer.")
    if value > maximum:
        raise ValidationError(f"Field '{name}' must be at most {maximum:,}. [VS-E105]")
    return value


def _validate_positive_float(
    name: str, value: Any, *, maximum: float = MAX_PARAMS_BILLIONS
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"Field '{name}' must be a positive number.")
    try:
        fval = float(value)
    except OverflowError:  # int too large to convert to float
        fval = math.inf
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValidationError(f"Field '{name}' must be a finite positive number.")
    if fval > maximum:
        raise ValidationError(f"Field '{name}' must be at most {maximum:,.0f}. [VS-E105]")
    return fval


def _merge_text_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Lift `text_config` of multimodal HF configs (Gemma 3, LLaVA, Mistral 3, Qwen3.5/4).

    Top-level keys win, so a user-added top-level `params_billions` is kept.
    """
    text_cfg = raw.get("text_config")
    if isinstance(text_cfg, dict) and "num_layers" not in raw and "num_hidden_layers" not in raw:
        return {**text_cfg, **{k: v for k, v in raw.items() if k != "text_config"}}
    return raw


def _lenient(
    parse: Callable[[], _T],
    raw: dict[str, Any],
    native_keys: tuple[str, ...],
    what: str,
    notes: list[Diagnostic],
) -> _T | None:
    try:
        return parse()
    except ValidationError as exc:
        if any(raw.get(key) is not None for key in native_keys):
            raise
        notes.append(Diagnostic("VS-W102", f"ignored {what} metadata ({exc}); sized as dense"))
        return None


def _first_present(raw: dict[str, Any], *keys: str) -> tuple[str, Any] | None:
    for key in keys:
        value = raw.get(key)
        if value is not None:
            return key, value
    return None


def _recurrent_state_bytes_per_layer(raw: dict[str, Any]) -> int | None:
    """Gated DeltaNet state per layer and sequence: S = Hv*dk*dv, conv R = (K-1)*channels."""
    if not all(raw.get(key) is not None for key in LINEAR_DIM_KEYS):
        return None
    hk, hv, dk, dv, kernel = (_validate_positive_int(key, raw[key]) for key in LINEAR_DIM_KEYS)
    ssm_state = hv * dk * dv
    conv_state = (kernel - 1) * (2 * hk * dk + hv * dv)
    return (ssm_state + conv_state) * RECURRENT_STATE_BYTES


def _parse_hybrid(
    raw: dict[str, Any], num_layers: int, notes: list[Diagnostic]
) -> HybridLayout | None:
    """Read native `kv_layers` or HF `layer_types` / `full_attention_interval`."""
    if raw.get("kv_layers") is not None:
        kv_layers = _validate_positive_int("kv_layers", raw["kv_layers"])
        if kv_layers > num_layers:
            raise ValidationError(
                f"kv_layers ({kv_layers}) cannot exceed num_layers ({num_layers}). [VS-E110]"
            )
    else:
        layer_types = raw.get("layer_types")
        interval = raw.get("full_attention_interval")
        if isinstance(layer_types, list) and layer_types:
            if len(layer_types) != num_layers or not all(isinstance(t, str) for t in layer_types):
                notes.append(
                    Diagnostic(
                        "VS-W102",
                        f"layer_types has {len(layer_types)} entries for {num_layers} layers; "
                        "every layer is sized as full attention",
                    )
                )
                return None
            unknown = sorted(
                {t for t in layer_types if t != LINEAR_ATTENTION and t not in ATTENTION_LAYER_TYPES}
            )
            if unknown:
                shown = ", ".join(sanitize_label(t, max_chars=40) for t in unknown[:3])
                notes.append(
                    Diagnostic(
                        "VS-W102",
                        f"layer type(s) {shown} sized as full attention (over-estimate)",
                    )
                )
            linear = sum(1 for t in layer_types if t == LINEAR_ATTENTION)
            if linear == 0:
                return None
            kv_layers = num_layers - linear
        elif interval is not None:
            step = _validate_positive_int("full_attention_interval", interval)
            if step == 1:
                return None
            kv_layers = num_layers // step
        else:
            return None
    if kv_layers == 0:
        raise ValidationError(
            "Architectures without any attention layer are not supported yet. [VS-E110]"
        )
    recurrent_layers = num_layers - kv_layers
    if recurrent_layers == 0:
        return None

    explicit = raw.get("recurrent_state_bytes_per_seq")
    if explicit is not None:
        state = _validate_positive_int(
            "recurrent_state_bytes_per_seq", explicit, maximum=MAX_CONTEXT_TOKENS
        )
    else:
        per_layer = _recurrent_state_bytes_per_layer(raw)
        if per_layer is None:
            notes.append(
                Diagnostic(
                    "VS-W102",
                    f"{recurrent_layers} linear-attention layers sized as full attention: "
                    "linear_* state dimensions are missing (over-estimate)",
                )
            )
            return None
        state = recurrent_layers * per_layer

    idx_heads = raw.get("indexer_kv_heads")
    idx_dim = raw.get("indexer_head_dim")
    has_indexer = idx_heads is not None and idx_dim is not None
    return HybridLayout(
        kv_layers=kv_layers,
        recurrent_layers=recurrent_layers,
        recurrent_state_bytes_per_seq=state,
        indexer_kv_heads=_validate_positive_int("indexer_kv_heads", idx_heads)
        if has_indexer
        else 0,
        indexer_head_dim=_validate_positive_int("indexer_head_dim", idx_dim) if has_indexer else 0,
    )


def _moe_layer_count(raw: dict[str, Any], num_layers: int) -> int:
    if raw.get("moe_layers") is not None:
        count = _validate_positive_int("moe_layers", raw["moe_layers"])
    else:
        count = num_layers
        dense_prefix = raw.get("first_k_dense_replace")  # DeepSeek
        if isinstance(dense_prefix, int) and not isinstance(dense_prefix, bool):
            count -= max(0, min(dense_prefix, num_layers))
        step = raw.get("decoder_sparse_step")  # Qwen2/3-MoE
        if isinstance(step, int) and not isinstance(step, bool) and step > 1:
            count = num_layers // step
        mlp_only = raw.get("mlp_only_layers")
        if isinstance(mlp_only, list):
            count -= len({i for i in mlp_only if isinstance(i, int) and 0 <= i < num_layers})
    if count <= 0 or count > num_layers:
        raise ValidationError(f"MoE layer count ({count}) must be 1..num_layers. [VS-E110]")
    return count


def _parse_moe(
    raw: dict[str, Any], num_layers: int, params_billions: float, notes: list[Diagnostic]
) -> MoESpec | None:
    found = _first_present(raw, "num_experts", "num_local_experts", "n_routed_experts")
    if found is None or found[1] in (0, 1):  # dense configs may carry num_experts: 0
        return None
    experts_key, experts_raw = found
    num_experts = _validate_positive_int(experts_key, experts_raw)
    per_token = _first_present(raw, "num_experts_per_tok", "num_experts_per_token", "moe_top_k")
    if per_token is None:
        return None
    experts_per_token = _validate_positive_int(per_token[0], per_token[1])
    if experts_per_token > num_experts:
        raise ValidationError(
            f"{per_token[0]} ({experts_per_token}) cannot exceed {experts_key} ({num_experts})."
        )
    moe_layers = _moe_layer_count(raw, num_layers)

    if raw.get("expert_params_billions") is not None:
        expert_params = _validate_positive_float(
            "expert_params_billions", raw["expert_params_billions"]
        )
    else:
        inter_keys = ["moe_intermediate_size"]
        if experts_key == "num_local_experts":  # Mixtral / gpt-oss: per-expert FFN size
            inter_keys.append("intermediate_size")
        inter = _first_present(raw, *inter_keys)
        if inter is None or raw.get("hidden_size") is None:
            return None
        hidden = _validate_positive_int("hidden_size", raw["hidden_size"])
        inter_size = _validate_positive_int(inter[0], inter[1])
        # gate + up + down projections per routed expert (SwiGLU)
        expert_params = moe_layers * num_experts * 3 * hidden * inter_size / 1e9

    shared_raw = _first_present(raw, "num_shared_experts", "n_shared_experts")
    if shared_raw is not None:
        shared = shared_raw[1] if isinstance(shared_raw[1], int) else 0
        shared = max(0, shared)
    else:
        shared_size = raw.get("shared_expert_intermediate_size")
        shared = 1 if isinstance(shared_size, int) and shared_size > 0 else 0

    active = raw.get("active_params_billions")
    active_params = (
        _validate_positive_float("active_params_billions", active) if active is not None else None
    )
    if expert_params > params_billions * (1 + 1e-9):
        notes.append(
            Diagnostic(
                "VS-W101",
                f"params_billions {params_billions:.2f}B is below the routed-expert weights alone "
                f"({expert_params:.2f}B); MoE VRAM needs the TOTAL parameter count because every "
                "expert stays resident (did you pass the active count?)",
            )
        )
    return MoESpec(
        num_experts=num_experts,
        experts_per_token=experts_per_token,
        shared_experts=shared,
        moe_layers=moe_layers,
        expert_params_billions=expert_params,
        active_params_billions=active_params,
    )


def _parse_host_params(raw: dict[str, Any]) -> float:
    """Weights normally kept off-GPU: Qwen4's n-gram embedding table ("engram")."""
    if raw.get("host_params_billions") is not None:
        return _validate_positive_float("host_params_billions", raw["host_params_billions"])
    rows_raw = raw.get("ngram_vocab_size_base")
    if rows_raw is None or raw.get("hidden_size") is None:
        return 0.0
    rows = _validate_positive_int("ngram_vocab_size_base", rows_raw, maximum=MAX_CONTEXT_TOKENS)
    hidden = _validate_positive_int("hidden_size", raw["hidden_size"])
    multiple = raw.get("make_ngram_vocab_size_divisible_by")
    if isinstance(multiple, int) and not isinstance(multiple, bool) and multiple > 1:
        rows = -(-rows // multiple) * multiple
    return rows * hidden / 1e9


def _architecture_from_dict(
    name: str,
    raw: dict[str, Any],
    *,
    source: str,
    params_override: float | None = None,
) -> ModelArchitecture:
    """Parse either native vram-sizer JSON or standard HuggingFace config.json."""
    raw = _merge_text_config(raw)
    layers_raw = raw.get("num_layers", raw.get("num_hidden_layers"))
    attn_raw = raw.get("num_attention_heads")
    kv_raw = raw.get("num_kv_heads", raw.get("num_key_value_heads", attn_raw))

    num_layers = _validate_positive_int("num_layers", layers_raw)
    num_attention_heads = _validate_positive_int("num_attention_heads", attn_raw)
    num_kv_heads = _validate_positive_int("num_kv_heads", kv_raw)

    if num_kv_heads > num_attention_heads:
        raise ValidationError(
            f"num_kv_heads ({num_kv_heads}) cannot exceed "
            f"num_attention_heads ({num_attention_heads})."
        )

    head_dim_raw = raw.get("head_dim")
    if head_dim_raw is not None:
        head_dim = _validate_positive_int("head_dim", head_dim_raw)
    else:
        hidden_raw = raw.get("hidden_size")
        if hidden_raw is None:
            raise ValidationError("Architecture JSON must provide 'head_dim' or 'hidden_size'.")
        hidden_size = _validate_positive_int("hidden_size", hidden_raw)
        if hidden_size % num_attention_heads != 0:
            raise ValidationError(
                f"hidden_size ({hidden_size}) must be divisible by "
                f"num_attention_heads ({num_attention_heads})."
            )
        head_dim = hidden_size // num_attention_heads

    params_raw = (
        params_override
        if params_override is not None
        else raw.get("params_billions", raw.get("parameters_billions"))
    )
    if params_raw is None:
        raise ValidationError(
            "Architecture JSON is missing 'params_billions'; provide it in JSON or via --params."
        )
    params_billions = _validate_positive_float("params_billions", params_raw)

    max_ctx_raw = raw.get("max_context", raw.get("max_position_embeddings"))
    max_context = (
        _validate_positive_int("max_context", max_ctx_raw, maximum=MAX_CONTEXT_TOKENS)
        if max_ctx_raw is not None
        else None
    )
    display_name = sanitize_label(str(raw.get("display_name") or raw.get("model_type") or name))

    notes: list[Diagnostic] = []
    hybrid = _lenient(
        lambda: _parse_hybrid(raw, num_layers, notes),
        raw,
        NATIVE_HYBRID_KEYS,
        "hybrid-attention",
        notes,
    )
    moe = _lenient(
        lambda: _parse_moe(raw, num_layers, params_billions, notes),
        raw,
        NATIVE_MOE_KEYS,
        "MoE",
        notes,
    )
    host_params = (
        _lenient(lambda: _parse_host_params(raw), raw, NATIVE_HOST_KEYS, "n-gram table", notes)
        or 0.0
    )
    if host_params > 0.0:
        expert_params = moe.expert_params_billions if moe is not None else 0.0
        if params_billions >= host_params + expert_params:
            notes.append(
                Diagnostic(
                    "VS-W104",
                    f"params_billions {params_billions:.2f}B looks like it includes the "
                    f"{host_params:.2f}B n-gram table, which is host-resident by default; "
                    "pass the backbone count without the table (e.g. 35.04 for Qwen4-35B-A3B)",
                )
            )
    if raw.get("kv_lora_rank") is not None:
        notes.append(
            Diagnostic(
                "VS-W105",
                "MLA attention (kv_lora_rank) detected: the GQA formula over-estimates its "
                "KV-cache many times over; MLA sizing is not implemented yet",
            )
        )
    revision_raw = raw.get("source_revision")
    revision = (
        sanitize_label(revision_raw, max_chars=120) if isinstance(revision_raw, str) else None
    )

    return ModelArchitecture(
        name=sanitize_label(name),
        display_name=display_name,
        params_billions=params_billions,
        num_layers=num_layers,
        num_attention_heads=num_attention_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_context=max_context,
        source=source,
        hybrid=hybrid,
        moe=moe,
        host_params_billions=host_params,
        revision=revision,
        notes=tuple(notes),
    )


def list_presets() -> tuple[ModelArchitecture, ...]:
    """Return all built-in model architecture presets sorted by name."""
    raw_map = _load_presets_raw()
    return tuple(
        _architecture_from_dict(name, raw_map[name], source="preset") for name in sorted(raw_map)
    )


def load_preset(name: str, *, params_override: float | None = None) -> ModelArchitecture:
    """Load a built-in preset by case-insensitive slug."""
    key = name.strip().lower()
    raw_map = _load_presets_raw()
    if key not in raw_map:
        available = ", ".join(sorted(raw_map))
        raise ValidationError(f"Unknown model preset '{name}'. Available presets: {available}")
    return _architecture_from_dict(
        key,
        raw_map[key],
        source="preset",
        params_override=params_override,
    )


def parse_gpu_spec(spec: str) -> tuple[float, ...]:
    """Parse a multi-GPU VRAM specification such as '2x24' or '16,12' into GiB limits."""
    cleaned = spec.strip()
    if not cleaned:
        raise ValidationError(
            "--gpus specification cannot be empty (e.g. '2x24' or '16,12'). [VS-E111]"
        )

    limits: list[float] = []
    for part in cleaned.split(","):
        token = part.strip().lower()
        if not token:
            raise ValidationError(
                f"Invalid --gpus entry in '{spec}'; "
                "expected 'NxGiB' or comma-separated GiB values. [VS-E111]"
            )
        if "x" in token:
            pieces = token.split("x")
            if len(pieces) != 2 or not pieces[0].strip() or not pieces[1].strip():
                raise ValidationError(
                    f"Invalid --gpus multiplier '{part.strip()}'; "
                    "expected format like '2x24'. [VS-E111]"
                )
            try:
                count = int(pieces[0].strip())
                gib = float(pieces[1].strip())
            except ValueError:
                raise ValidationError(
                    f"Invalid --gpus multiplier '{part.strip()}'; "
                    "expected integer count and GiB. [VS-E111]"
                ) from None
            if count <= 0 or count > MAX_GPU_COUNT:
                raise ValidationError(
                    f"--gpus count must be between 1 and {MAX_GPU_COUNT}. [VS-E111]"
                )
            if not math.isfinite(gib) or gib <= 0.0 or gib > MAX_VRAM_LIMIT_GIB:
                raise ValidationError(
                    f"--gpus VRAM value must be finite and at most "
                    f"{MAX_VRAM_LIMIT_GIB:,.0f} GiB. [VS-E111]"
                )
            if len(limits) + count > MAX_GPU_COUNT:
                raise ValidationError(f"Total GPU count cannot exceed {MAX_GPU_COUNT}. [VS-E111]")
            limits.extend([gib] * count)
        else:
            try:
                gib = float(token)
            except ValueError:
                raise ValidationError(
                    f"Invalid --gpus VRAM value '{part.strip()}'; "
                    "expected positive GiB number. [VS-E111]"
                ) from None
            if not math.isfinite(gib) or gib <= 0.0 or gib > MAX_VRAM_LIMIT_GIB:
                raise ValidationError(
                    f"--gpus VRAM value must be finite and at most "
                    f"{MAX_VRAM_LIMIT_GIB:,.0f} GiB. [VS-E111]"
                )
            if len(limits) + 1 > MAX_GPU_COUNT:
                raise ValidationError(f"Total GPU count cannot exceed {MAX_GPU_COUNT}. [VS-E111]")
            limits.append(gib)

    return tuple(limits)


def _apportion_integer(total: int, weights: Sequence[float]) -> list[int]:
    """Deterministically apportion an integer across buckets via largest-remainder."""
    if total <= 0 or not weights:
        return [0] * len(weights)
    w_sum = sum(weights)
    if w_sum <= 0.0:
        w_eff = [1.0] * len(weights)
        w_sum = float(len(weights))
    else:
        w_eff = list(weights)
    exact = [total * (w / w_sum) for w in w_eff]
    floors = [math.floor(x) for x in exact]
    remainder = total - sum(floors)
    order = sorted(
        range(len(weights)), key=lambda i: (exact[i] - floors[i], w_eff[i], -i), reverse=True
    )
    for idx in order[:remainder]:
        floors[idx] += 1
    return floors


def _plan_gpu_splits(
    gpu_limits: tuple[float, ...],
    num_layers: int,
    weight_bytes: int,
    kv_cache_bytes: int,
    overhead_per_gpu_bytes: int,
) -> tuple[GpuSplit, ...]:
    """Distribute layers, weights, and KV-cache proportionally across GPUs."""
    avail = [max(0.0, limit * GIB - overhead_per_gpu_bytes) for limit in gpu_limits]
    cap_weights = avail if sum(avail) > 0.0 else list(gpu_limits)
    layer_counts = _apportion_integer(num_layers, cap_weights)
    share_weights = [float(lc) for lc in layer_counts]
    weight_shares = _apportion_integer(weight_bytes, share_weights)
    kv_shares = _apportion_integer(kv_cache_bytes, share_weights)

    splits: list[GpuSplit] = []
    for idx, limit_gib in enumerate(gpu_limits):
        w_b = weight_shares[idx]
        kv_b = kv_shares[idx]
        tot_b = w_b + kv_b + overhead_per_gpu_bytes
        splits.append(
            GpuSplit(
                gpu_index=idx,
                limit_gib=limit_gib,
                layers=layer_counts[idx],
                weight_bytes=w_b,
                kv_cache_bytes=kv_b,
                cuda_overhead_bytes=overhead_per_gpu_bytes,
                total_bytes=tot_b,
            )
        )
    return tuple(splits)


def load_architecture(
    model_or_path: str,
    *,
    params_override: float | None = None,
    require_gguf: bool = False,
) -> ModelArchitecture:
    """Resolve a built-in preset slug, custom JSON / HF config.json, or GGUF v2/v3 file."""
    cleaned = model_or_path.strip()
    if not cleaned:
        raise ValidationError("Model preset name or JSON file path cannot be empty.")

    if is_network_path(cleaned):
        raise ValidationError(
            f"Refusing to access network or remote path '{redact_path(cleaned)}' "
            "(offline read-only policy). [VS-E112]"
        )

    raw_map = _load_presets_raw()
    if not require_gguf and cleaned.lower() in raw_map:
        return load_preset(cleaned.lower(), params_override=params_override)

    candidate = Path(cleaned)
    looks_like_path = (
        require_gguf
        or cleaned.lower().endswith((".json", ".gguf"))
        or "/" in cleaned
        or "\\" in cleaned
    )
    if not looks_like_path:
        # Check if a local file in cwd matches, safely without probing network targets.
        resolved_probe = safe_resolve(candidate)
        if resolved_probe.exists():
            looks_like_path = True
    if not looks_like_path:
        available = ", ".join(sorted(raw_map))
        raise ValidationError(
            f"Unknown model preset '{cleaned}'. Use a built-in preset ({available}) "
            "or pass a path to a custom JSON config file."
        )

    resolved = safe_resolve(candidate)
    model_name = candidate.stem
    if not require_gguf and resolved.is_dir():
        # Resolve before probing: `is_file()` follows a config.json symlinked to a share.
        nested = safe_resolve(resolved / "config.json")
        if nested.is_file():
            model_name = candidate.name  # a downloaded HF model folder
            resolved = nested
    if not resolved.is_file():
        if require_gguf:
            raise ValidationError(f"GGUF model file not found: {redact_path(cleaned)} [VS-E106]")
        raise ValidationError(f"Custom model JSON file not found: {redact_path(cleaned)}")

    shown = redact_path(cleaned)
    if require_gguf or resolved.suffix.lower() == ".gguf":
        return load_gguf_architecture(resolved, shown, params_override=params_override)

    raw_bytes = _read_bounded_or_gguf(resolved, shown)
    if raw_bytes is None:
        return load_gguf_architecture(resolved, shown, params_override=params_override)

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        hint = ""
        if raw_bytes[:2] in _UTF16_BOMS:
            hint = (
                " (the file is UTF-16, typical of Windows PowerShell 5.1 '>' or Out-File; "
                "re-save it as UTF-8, e.g. Set-Content -Encoding utf8)"
            )
        raise ValidationError(
            f"Invalid UTF-8 in model JSON '{shown}': {exc.reason}{hint}"
        ) from None

    try:
        payload = json.loads(decoded)
    except json.JSONDecodeError as exc:
        raise ValidationError(
            f"Malformed JSON in '{shown}' at line {exc.lineno}: {exc.msg}"
        ) from None
    except RecursionError:
        raise ValidationError(
            f"Model JSON '{shown}' is nested too deeply to parse. [VS-E107]"
        ) from None

    if not isinstance(payload, dict):
        raise ValidationError(f"Model JSON '{shown}' must be a JSON object.")

    return _architecture_from_dict(
        model_name,
        payload,
        source=sanitize_label(str(candidate), max_chars=400),
        params_override=params_override,
    )


def _read_bounded_or_gguf(candidate: Path, shown: str) -> bytes | None:
    """Read at most MAX_CONFIG_BYTES; return None if the first 4 bytes are GGUF magic."""
    try:
        with candidate.open("rb") as fh:
            head = fh.read(len(GGUF_MAGIC))
            if head == GGUF_MAGIC:
                return None
            if os.fstat(fh.fileno()).st_size > MAX_CONFIG_BYTES:
                raise ValidationError(
                    f"Model JSON file exceeds {MAX_CONFIG_BYTES} byte limit: {shown}"
                )
            data = head + fh.read(MAX_CONFIG_BYTES + 1 - len(head))
    except OSError as exc:
        # str(exc) embeds a repr() of the path; report only the reason.
        reason = exc.strerror or type(exc).__name__
        raise ValidationError(f"Cannot read model JSON '{shown}': {reason}. [VS-E108]") from None
    if len(data) > MAX_CONFIG_BYTES:  # size grew, or st_size lied (procfs, pipes)
        raise ValidationError(f"Model JSON file exceeds {MAX_CONFIG_BYTES} byte limit: {shown}")
    return data


def calculate_vram(
    arch: ModelArchitecture,
    *,
    context_length: int = 4096,
    batch_size: int = 1,
    weight_quant: str = "fp16",
    kv_quant: str = "fp16",
    cuda_overhead_mib: float = 1024.0,
    vram_limit_gib: float | None = None,
    parallel_slots: int | None = None,
    context_scope: str | None = None,
    cpu_moe_layers: int | None = None,
    ngram_table: str | None = None,
    gpu_limits: Sequence[float] | None = None,
    warn_shared_vram: bool = False,
) -> VramBreakdown:
    """Compute exact deterministic VRAM requirements for weights, KV-cache, and overhead.

    v0.2.0 keyword arguments (all default to v0.1.x behaviour):

    - ``parallel_slots``: concurrent server slots (llama.cpp ``-np``, ``OLLAMA_NUM_PARALLEL``,
      vLLM ``--max-num-seqs``). Each slot holds its own recurrent state. Exclusive with
      ``batch_size > 1``.
    - ``context_scope``: ``"per-slot"`` (default; every slot may fill ``context_length``,
      as Ollama and vLLM worst case) or ``"total"`` (``context_length`` is the pool that all
      slots share, as llama.cpp ``-c``).
    - ``cpu_moe_layers``: number of MoE layers whose routed experts stay in system RAM
      (llama.cpp ``--n-cpu-moe``); clamped to the MoE layer count.
    - ``ngram_table``: ``"host"`` (default) or ``"gpu"`` for models with an n-gram table.
    """
    if isinstance(context_length, bool) or context_length <= 0:
        raise ValidationError("context_length must be a positive integer.")
    if context_length > MAX_CONTEXT_TOKENS:
        raise ValidationError(f"context_length must be at most {MAX_CONTEXT_TOKENS:,}. [VS-E105]")
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValidationError("batch_size must be a positive integer.")
    if batch_size > MAX_BATCH_SIZE:
        raise ValidationError(f"batch_size must be at most {MAX_BATCH_SIZE:,}. [VS-E105]")
    if not math.isfinite(cuda_overhead_mib) or cuda_overhead_mib < 0.0:
        raise ValidationError("cuda_overhead_mib must be a finite non-negative number.")
    if cuda_overhead_mib > MAX_OVERHEAD_MIB:
        raise ValidationError(
            f"cuda_overhead_mib must be at most {MAX_OVERHEAD_MIB:,.0f}. [VS-E105]"
        )

    wq = weight_quant.strip().lower()
    if wq == "gguf":
        if arch.gguf is None:
            raise ValidationError(
                "Weight quantization 'gguf' requires a GGUF model file. [VS-E106]"
            )
    elif wq not in WEIGHT_BYTES_PER_PARAM:
        opts = ", ".join(WEIGHT_BYTES_PER_PARAM)
        raise ValidationError(f"Invalid weight quantization '{weight_quant}'. Supported: {opts}")

    kq = kv_quant.strip().lower()
    if kq not in KV_BYTES_PER_ELEMENT:
        opts = ", ".join(KV_BYTES_PER_ELEMENT)
        raise ValidationError(f"Invalid KV-cache quantization '{kv_quant}'. Supported: {opts}")

    if vram_limit_gib is not None and (not math.isfinite(vram_limit_gib) or vram_limit_gib <= 0.0):
        raise ValidationError("vram_limit_gib must be a finite positive number.")
    if vram_limit_gib is not None and vram_limit_gib > MAX_VRAM_LIMIT_GIB:
        raise ValidationError(
            f"vram_limit_gib must be at most {MAX_VRAM_LIMIT_GIB:,.0f}. [VS-E105]"
        )

    gpu_tuple: tuple[float, ...] = ()
    if gpu_limits is not None:
        if vram_limit_gib is not None:
            raise ValidationError("Use either --vram-limit or --gpus, not both. [VS-E111]")
        gpu_tuple = tuple(float(g) for g in gpu_limits)
        if not gpu_tuple or len(gpu_tuple) > MAX_GPU_COUNT:
            raise ValidationError(
                f"gpu_limits must contain between 1 and {MAX_GPU_COUNT} GPU capacities. [VS-E111]"
            )
        for limit_val in gpu_tuple:
            if not math.isfinite(limit_val) or limit_val <= 0.0 or limit_val > MAX_VRAM_LIMIT_GIB:
                raise ValidationError(
                    f"Each GPU limit must be finite and at most "
                    f"{MAX_VRAM_LIMIT_GIB:,.0f} GiB. [VS-E111]"
                )

    if arch.gguf is not None:
        if wq == "gguf" and not arch.gguf.weights_known:
            raise ValidationError(
                "This GGUF file cannot size its own weights (no tensor data, or tensor types "
                "unknown to this version in a partial file); pass -w <quant>. [VS-E113]"
            )
        partial = wq == "gguf" or not arch.gguf.params_known
        if arch.gguf.split_count > 1 and partial and (vram_limit_gib is not None or gpu_tuple):
            raise ValidationError(
                f"Shard {arch.gguf.split_index + 1} of {arch.gguf.split_count} alone cannot answer "
                "a VRAM limit check; pass --params <total billions> and -w <quant> to size the "
                "whole model. [VS-E114]"
            )

    warnings: list[Diagnostic] = list(arch.notes)

    # Concurrency: `sequences` own a recurrent state each; `kv_multiplier` scales the
    # per-token KV-cache (1 when `context_length` is a pool shared by all slots).
    scope: str | None = None
    if parallel_slots is not None:
        if isinstance(parallel_slots, bool) or not isinstance(parallel_slots, int):
            raise ValidationError("parallel_slots must be a positive integer. [VS-E101]")
        if parallel_slots <= 0:
            raise ValidationError("parallel_slots must be a positive integer. [VS-E101]")
        if parallel_slots > MAX_BATCH_SIZE:
            raise ValidationError(f"parallel_slots must be at most {MAX_BATCH_SIZE:,}. [VS-E105]")
        if batch_size != 1:
            raise ValidationError(
                "Use either --batch-size or --parallel-slots, not both "
                "(both count concurrent sequences). [VS-E101]"
            )
        scope = context_scope or "per-slot"
    elif context_scope is not None:
        raise ValidationError("--context-scope needs --parallel-slots. [VS-E102]")
    if scope is not None and scope not in CONTEXT_SCOPES:
        raise ValidationError(
            f"context_scope must be one of {', '.join(CONTEXT_SCOPES)}. [VS-E102]"
        )
    sequences = parallel_slots if parallel_slots is not None else batch_size
    kv_multiplier = 1 if scope == "total" else sequences
    if scope == "total" and context_length < sequences:
        raise ValidationError(
            f"--context-scope total shares {context_length:,} tokens across {sequences} slots; "
            "give every slot at least one token. [VS-E102]"
        )

    offload_layers = 0
    if cpu_moe_layers is not None:
        if isinstance(cpu_moe_layers, bool) or not isinstance(cpu_moe_layers, int):
            raise ValidationError("cpu_moe_layers must be a non-negative integer. [VS-E103]")
        if cpu_moe_layers < 0:
            raise ValidationError("cpu_moe_layers must be a non-negative integer. [VS-E103]")
        if arch.moe is None:
            raise ValidationError(
                f"--cpu-moe/--n-cpu-moe need an MoE architecture; {arch.name} has no "
                "experts (num_experts). [VS-E103]"
            )
        if arch.moe.expert_params_billions > arch.params_billions:
            raise ValidationError(
                f"Cannot offload experts: params_billions ({arch.params_billions:.2f}) is below "
                f"the routed-expert weights ({arch.moe.expert_params_billions:.2f}); pass the "
                "TOTAL parameter count. [VS-E103]"
            )
        offload_layers = min(cpu_moe_layers, arch.moe.moe_layers)
        if cpu_moe_layers > arch.moe.moe_layers:
            warnings.append(
                Diagnostic(
                    "VS-W103",
                    f"--n-cpu-moe {cpu_moe_layers} exceeds the {arch.moe.moe_layers} MoE layers; "
                    "all routed experts are offloaded",
                )
            )

    if ngram_table is not None:
        if ngram_table not in NGRAM_PLACEMENTS:
            raise ValidationError(
                f"ngram_table must be one of {', '.join(NGRAM_PLACEMENTS)}. [VS-E104]"
            )
        if arch.host_params_billions <= 0.0:
            raise ValidationError(
                f"--ngram-table applies only to models with an n-gram embedding table; "
                f"{arch.name} has none. [VS-E104]"
            )
    ngram_on_gpu = ngram_table == "gpu"

    offloaded_expert_bytes = 0
    if wq == "gguf":
        assert arch.gguf is not None
        exact_bytes = arch.gguf.exact_weight_bytes
        if offload_layers == 0:
            weight_bytes = exact_bytes
        else:
            assert arch.moe is not None
            if arch.gguf.expert_weight_bytes > 0:
                offloaded_expert_bytes = (
                    arch.gguf.expert_weight_bytes * offload_layers // arch.moe.moe_layers
                )
            else:
                offload_frac = min(
                    1.0,
                    (arch.moe.expert_params_billions * offload_layers / arch.moe.moe_layers)
                    / arch.params_billions,
                )
                offloaded_expert_bytes = round(exact_bytes * offload_frac)
            weight_bytes = max(0, exact_bytes - offloaded_expert_bytes)
        rate = WEIGHT_BYTES_PER_PARAM["q8_0"]
    else:
        rate = WEIGHT_BYTES_PER_PARAM[wq]
        if offload_layers == 0:
            weight_bytes = round(arch.params_billions * 1_000_000_000 * rate)  # v0.1.x expression
        else:
            assert arch.moe is not None
            offloaded = arch.moe.expert_params_billions * offload_layers / arch.moe.moe_layers
            weight_bytes = round((arch.params_billions - offloaded) * 1_000_000_000 * rate)
            offloaded_expert_bytes = round(offloaded * 1_000_000_000 * rate)
    # GGUF builds store the table at q8_0 or a ~5-bit type independently of the main weights:
    # never size it below q8_0 so a GPU placement is not under-estimated.
    ngram_table_bytes = round(
        arch.host_params_billions * 1_000_000_000 * max(rate, WEIGHT_BYTES_PER_PARAM["q8_0"])
    )
    if ngram_on_gpu:
        weight_bytes += ngram_table_bytes

    kv_element = KV_BYTES_PER_ELEMENT[kq]
    kv_layers = arch.kv_layers
    kv_bytes_per_token = round(2 * kv_layers * arch.num_kv_heads * arch.head_dim * kv_element)
    indexer_bytes_per_token = 0
    recurrent_per_seq = 0
    if arch.hybrid is not None:
        # Sparse-attention indexer keeps one K per token per attention layer; the 4:1 block
        # compression is ignored on purpose (conservative).
        indexer_bytes_per_token = round(
            kv_layers * arch.hybrid.indexer_kv_heads * arch.hybrid.indexer_head_dim * kv_element
        )
        recurrent_per_seq = arch.hybrid.recurrent_state_bytes_per_seq
    kv_bytes_per_token += indexer_bytes_per_token
    recurrent_state_bytes = sequences * recurrent_per_seq
    kv_cache_bytes = context_length * kv_multiplier * kv_bytes_per_token + recurrent_state_bytes
    per_gpu_overhead_bytes = round(cuda_overhead_mib * MIB)

    gpu_splits: tuple[GpuSplit, ...] = ()
    effective_limit_gib = vram_limit_gib
    if gpu_tuple:
        cuda_overhead_bytes = per_gpu_overhead_bytes * len(gpu_tuple)
        total_bytes = weight_bytes + kv_cache_bytes + cuda_overhead_bytes
        gpu_splits = _plan_gpu_splits(
            gpu_tuple,
            arch.num_layers,
            weight_bytes,
            kv_cache_bytes,
            per_gpu_overhead_bytes,
        )
        effective_limit_gib = sum(gpu_tuple)
        per_gpu_safe: list[int] = []
        for gs in gpu_splits:
            g_limit_bytes = round(gs.limit_gib * GIB)
            if gs.layers == 0:
                if per_gpu_overhead_bytes > g_limit_bytes:
                    per_gpu_safe.append(0)
                continue
            share = gs.layers / arch.num_layers
            g_recurrent = round(recurrent_state_bytes * share)
            g_avail = g_limit_bytes - gs.weight_bytes - per_gpu_overhead_bytes - g_recurrent
            g_kv_per_tok = max(1, round(kv_multiplier * kv_bytes_per_token * share))
            per_gpu_safe.append(0 if g_avail <= 0 else g_avail // g_kv_per_tok)
        max_safe_context = min(per_gpu_safe) if per_gpu_safe else 0
    else:
        cuda_overhead_bytes = per_gpu_overhead_bytes
        total_bytes = weight_bytes + kv_cache_bytes + cuda_overhead_bytes
        max_safe_context = None
        if effective_limit_gib is not None:
            limit_bytes = round(effective_limit_gib * GIB)
            available_for_kv = (
                limit_bytes - weight_bytes - cuda_overhead_bytes - recurrent_state_bytes
            )
            if available_for_kv <= 0:
                max_safe_context = 0
            else:
                max_safe_context = available_for_kv // (kv_multiplier * kv_bytes_per_token)

    will_have_extensions = (
        arch.is_extended
        or parallel_slots is not None
        or offload_layers > 0
        or ngram_on_gpu
        or bool(gpu_splits)
    )
    if will_have_extensions or warn_shared_vram:
        if gpu_splits:
            if all(g.fits for g in gpu_splits):
                hottest = max(gpu_splits, key=lambda g: g.utilization_pct)
                if hottest.utilization_pct > WDDM_SHARED_VRAM_THRESHOLD * 100.0:
                    warnings.append(
                        Diagnostic(
                            "VS-W107",
                            f"GPU {hottest.gpu_index} VRAM utilization is "
                            f"{hottest.utilization_pct:.1f}% of {hottest.limit_gib:.2f} GiB "
                            "(>90%); on Windows WDDM this risks shared-GPU-memory spill and "
                            "CUDA instability (reserve ~10% headroom)",
                        )
                    )
        elif effective_limit_gib is not None:
            total_gib_val = total_bytes / GIB
            if (
                total_gib_val <= effective_limit_gib
                and (total_gib_val / effective_limit_gib) > WDDM_SHARED_VRAM_THRESHOLD
            ):
                pct = (total_gib_val / effective_limit_gib) * 100.0
                warnings.append(
                    Diagnostic(
                        "VS-W107",
                        f"VRAM utilization is {pct:.1f}% of {effective_limit_gib:.2f} GiB "
                        "(>90%); on Windows WDDM this risks shared-GPU-memory spill and "
                        "CUDA instability (reserve ~10% headroom)",
                    )
                )

    return VramBreakdown(
        model_name=arch.name,
        display_name=arch.display_name,
        params_billions=arch.params_billions,
        weight_quant=wq,
        kv_quant=kq,
        context_length=context_length,
        batch_size=kv_multiplier,
        kv_bytes_per_token=kv_bytes_per_token,
        weight_bytes=weight_bytes,
        kv_cache_bytes=kv_cache_bytes,
        cuda_overhead_bytes=cuda_overhead_bytes,
        total_bytes=total_bytes,
        vram_limit_gib=effective_limit_gib,
        max_safe_context=max_safe_context,
        architecture=arch,
        parallel_slots=parallel_slots,
        context_scope=scope,
        sequences=sequences,
        indexer_kv_bytes_per_token=indexer_bytes_per_token,
        recurrent_state_bytes=recurrent_state_bytes,
        cpu_moe_layers=offload_layers,
        offloaded_expert_bytes=offloaded_expert_bytes,
        ngram_table_bytes=ngram_table_bytes,
        ngram_on_gpu=ngram_on_gpu,
        warnings=tuple(warnings),
        gpu_splits=gpu_splits,
    )


def generate_context_steps(
    min_context: int,
    max_context: int,
    step_spec: str = "x2",
) -> tuple[int, ...]:
    """Build deterministic context length progression (geometric 'x2' or linear integer)."""
    if min_context <= 0 or max_context <= 0:
        raise ValidationError("min_context and max_context must be positive integers.")
    if max(min_context, max_context) > MAX_CONTEXT_TOKENS:
        raise ValidationError(
            f"min_context and max_context must be at most {MAX_CONTEXT_TOKENS:,}. [VS-E105]"
        )
    if min_context > max_context:
        raise ValidationError(
            f"min_context ({min_context}) cannot exceed max_context ({max_context})."
        )

    cleaned = step_spec.strip().lower()
    if not cleaned:
        raise ValidationError("step cannot be empty (e.g., 'x2' or '4096').")

    contexts: list[int] = [min_context]
    if cleaned.startswith("x"):
        try:
            factor = float(cleaned[1:])
        except ValueError:
            raise ValidationError(
                f"Invalid geometric step '{step_spec}'; expected format like 'x2' or 'x1.5'."
            ) from None
        if not math.isfinite(factor) or factor <= 1.0:
            raise ValidationError("Geometric step multiplier must be strictly greater than 1.0.")

        current = float(min_context)
        while len(contexts) < MAX_MATRIX_STEPS:
            product = current * factor
            if product > max_context + 1.0:  # same break as below, but before round(inf)
                break
            nxt = round(product)
            if nxt <= contexts[-1]:
                nxt = contexts[-1] + 1
            if nxt > max_context:
                break
            contexts.append(nxt)
            current = float(nxt)
    else:
        try:
            delta = int(cleaned)
        except ValueError:
            raise ValidationError(
                f"Invalid linear step '{step_spec}'; expected positive integer or 'x<mult>'."
            ) from None
        if delta <= 0:
            raise ValidationError("Linear step size must be a positive integer.")

        nxt_int = min_context + delta
        while nxt_int <= max_context and len(contexts) < MAX_MATRIX_STEPS:
            contexts.append(nxt_int)
            nxt_int += delta

    if contexts[-1] != max_context and len(contexts) < MAX_MATRIX_STEPS:
        contexts.append(max_context)

    return tuple(contexts)


def evaluate_matrix(
    arch: ModelArchitecture,
    *,
    min_context: int = 2048,
    max_context: int = 131072,
    step_spec: str = "x2",
    batch_size: int = 1,
    weight_quant: str = "q4_k_m",
    kv_quant: str = "fp16",
    cuda_overhead_mib: float = 1024.0,
    vram_limit_gib: float | None = None,
    parallel_slots: int | None = None,
    context_scope: str | None = None,
    cpu_moe_layers: int | None = None,
    ngram_table: str | None = None,
    gpu_limits: Sequence[float] | None = None,
    warn_shared_vram: bool = False,
) -> tuple[MatrixRow, ...]:
    """Evaluate VRAM across a progression of context lengths."""
    contexts = generate_context_steps(min_context, max_context, step_spec)
    return tuple(
        MatrixRow(
            context_length=ctx,
            breakdown=calculate_vram(
                arch,
                context_length=ctx,
                batch_size=batch_size,
                weight_quant=weight_quant,
                kv_quant=kv_quant,
                cuda_overhead_mib=cuda_overhead_mib,
                vram_limit_gib=vram_limit_gib,
                parallel_slots=parallel_slots,
                context_scope=context_scope,
                cpu_moe_layers=cpu_moe_layers,
                ngram_table=ngram_table,
                gpu_limits=gpu_limits,
                warn_shared_vram=warn_shared_vram,
            ),
        )
        for ctx in contexts
    )
