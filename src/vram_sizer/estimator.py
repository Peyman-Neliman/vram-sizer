"""Deterministic VRAM, KV-cache, and safe-context calculation engine."""

from __future__ import annotations

import json
import math
from importlib import resources
from pathlib import Path
from typing import Any

from vram_sizer.models import GIB, MIB, MatrixRow, ModelArchitecture, ValidationError, VramBreakdown
from vram_sizer.redactor import redact_path

MAX_CONFIG_BYTES = 5 * 1024 * 1024  # 5 MiB safety cap
MAX_MATRIX_STEPS = 256

# Effective bytes per parameter for llama.cpp/GGUF weight types, calibrated to
# published GGUF file sizes (whole file / parameter count) so that estimates err
# high, never low: an under-estimate turns into a "FITS" verdict that OOMs.
#
# Reference files (bartowski quantizations):
#   Llama-3.1-8B-Instruct (8.03B): Q8_0 8.54 GB, Q6_K 6.60 GB, Q5_K_M 5.73 GB,
#     Q4_K_M 4,920,739,168 B, Q4_0 4.68 GB, IQ3_XS 3.52 GB (Llama-3-8B), Q2_K 3.18 GB
#   Qwen2.5-32B-Instruct (32.76B): Q6_K 26.89 GB, Q5_K_M 23.26 GB, Q4_K_M 19.85 GB,
#     Q4_0 18.71 GB, Q2_K 12.3 GB
# Every rate is >= its block-format floor (Q8_0 34 B/32 w, Q4_0 18 B/32 w,
# Q6_K 210 B/256 w, Q5_K 176 B/256 w, Q4_K 144 B/256 w, Q2_K 84 B/256 w); "_M"
# mixes and the Q6_K output tensor push real files above those floors.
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
    "iq3_xs": 0.4385,
    "q2_k": 0.3960,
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


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValidationError(f"Field '{name}' must be a positive integer.")
    return value


def _validate_positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"Field '{name}' must be a positive number.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValidationError(f"Field '{name}' must be a finite positive number.")
    return fval


def _architecture_from_dict(
    name: str,
    raw: dict[str, Any],
    *,
    source: str,
    params_override: float | None = None,
) -> ModelArchitecture:
    """Parse either native vram-sizer JSON or standard HuggingFace config.json."""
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
        _validate_positive_int("max_context", max_ctx_raw) if max_ctx_raw is not None else None
    )
    display_name = str(raw.get("display_name") or raw.get("model_type") or name)

    return ModelArchitecture(
        name=name,
        display_name=display_name,
        params_billions=params_billions,
        num_layers=num_layers,
        num_attention_heads=num_attention_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_context=max_context,
        source=source,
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


def load_architecture(
    model_or_path: str,
    *,
    params_override: float | None = None,
) -> ModelArchitecture:
    """Resolve either a built-in preset slug or a custom JSON / HuggingFace config.json file."""
    cleaned = model_or_path.strip()
    if not cleaned:
        raise ValidationError("Model preset name or JSON file path cannot be empty.")

    raw_map = _load_presets_raw()
    if cleaned.lower() in raw_map:
        return load_preset(cleaned.lower(), params_override=params_override)

    candidate = Path(cleaned)
    looks_like_path = (
        cleaned.lower().endswith(".json") or "/" in cleaned or "\\" in cleaned or candidate.exists()
    )
    if not looks_like_path:
        available = ", ".join(sorted(raw_map))
        raise ValidationError(
            f"Unknown model preset '{cleaned}'. Use a built-in preset ({available}) "
            "or pass a path to a custom JSON config file."
        )

    if not candidate.is_file():
        raise ValidationError(f"Custom model JSON file not found: {redact_path(cleaned)}")

    raw_bytes = candidate.read_bytes()
    if len(raw_bytes) > MAX_CONFIG_BYTES:
        raise ValidationError(
            f"Model JSON file exceeds {MAX_CONFIG_BYTES} byte limit: {redact_path(cleaned)}"
        )

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValidationError(
            f"Invalid UTF-8 in model JSON '{redact_path(cleaned)}': {exc.reason}"
        ) from None

    try:
        payload = json.loads(decoded)
    except json.JSONDecodeError as exc:
        raise ValidationError(
            f"Malformed JSON in '{redact_path(cleaned)}' at line {exc.lineno}: {exc.msg}"
        ) from None

    if not isinstance(payload, dict):
        raise ValidationError(f"Model JSON '{redact_path(cleaned)}' must be a JSON object.")

    return _architecture_from_dict(
        candidate.stem,
        payload,
        source=redact_path(str(candidate)),
        params_override=params_override,
    )


def calculate_vram(
    arch: ModelArchitecture,
    *,
    context_length: int = 4096,
    batch_size: int = 1,
    weight_quant: str = "fp16",
    kv_quant: str = "fp16",
    cuda_overhead_mib: float = 1024.0,
    vram_limit_gib: float | None = None,
) -> VramBreakdown:
    """Compute exact deterministic VRAM requirements for weights, KV-cache, and overhead."""
    if isinstance(context_length, bool) or context_length <= 0:
        raise ValidationError("context_length must be a positive integer.")
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValidationError("batch_size must be a positive integer.")
    if not math.isfinite(cuda_overhead_mib) or cuda_overhead_mib < 0.0:
        raise ValidationError("cuda_overhead_mib must be a finite non-negative number.")

    wq = weight_quant.strip().lower()
    if wq not in WEIGHT_BYTES_PER_PARAM:
        opts = ", ".join(WEIGHT_BYTES_PER_PARAM)
        raise ValidationError(f"Invalid weight quantization '{weight_quant}'. Supported: {opts}")

    kq = kv_quant.strip().lower()
    if kq not in KV_BYTES_PER_ELEMENT:
        opts = ", ".join(KV_BYTES_PER_ELEMENT)
        raise ValidationError(f"Invalid KV-cache quantization '{kv_quant}'. Supported: {opts}")

    if vram_limit_gib is not None and (not math.isfinite(vram_limit_gib) or vram_limit_gib <= 0.0):
        raise ValidationError("vram_limit_gib must be a finite positive number.")

    weight_bytes = round(arch.params_billions * 1_000_000_000 * WEIGHT_BYTES_PER_PARAM[wq])
    kv_bytes_per_token = round(
        2 * arch.num_layers * arch.num_kv_heads * arch.head_dim * KV_BYTES_PER_ELEMENT[kq]
    )
    kv_cache_bytes = context_length * batch_size * kv_bytes_per_token
    cuda_overhead_bytes = round(cuda_overhead_mib * MIB)
    total_bytes = weight_bytes + kv_cache_bytes + cuda_overhead_bytes

    max_safe_context: int | None = None
    if vram_limit_gib is not None:
        limit_bytes = round(vram_limit_gib * GIB)
        available_for_kv = limit_bytes - weight_bytes - cuda_overhead_bytes
        if available_for_kv <= 0:
            max_safe_context = 0
        else:
            max_safe_context = available_for_kv // (batch_size * kv_bytes_per_token)

    return VramBreakdown(
        model_name=arch.name,
        display_name=arch.display_name,
        params_billions=arch.params_billions,
        weight_quant=wq,
        kv_quant=kq,
        context_length=context_length,
        batch_size=batch_size,
        kv_bytes_per_token=kv_bytes_per_token,
        weight_bytes=weight_bytes,
        kv_cache_bytes=kv_cache_bytes,
        cuda_overhead_bytes=cuda_overhead_bytes,
        total_bytes=total_bytes,
        vram_limit_gib=vram_limit_gib,
        max_safe_context=max_safe_context,
    )


def generate_context_steps(
    min_context: int,
    max_context: int,
    step_spec: str = "x2",
) -> tuple[int, ...]:
    """Build deterministic context length progression (geometric 'x2' or linear integer)."""
    if min_context <= 0 or max_context <= 0:
        raise ValidationError("min_context and max_context must be positive integers.")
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
            nxt = round(current * factor)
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
            ),
        )
        for ctx in contexts
    )
