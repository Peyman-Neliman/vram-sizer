"""Pure-stdlib GGUF v2/v3 binary header and tensor-descriptor reader.

Reads only the GGUF header, selected architecture metadata, and tensor info descriptors;
never maps or reads multi-GB tensor payloads and skips large metadata arrays in O(1).
"""

from __future__ import annotations

import math
import os
import re
import struct
from pathlib import Path
from typing import BinaryIO

from vram_sizer.models import (
    Diagnostic,
    GgufInfo,
    HybridLayout,
    ModelArchitecture,
    MoESpec,
    ValidationError,
)
from vram_sizer.redactor import redact_path, sanitize_label

GGUF_MAGIC = b"GGUF"
SUPPORTED_GGUF_VERSIONS = frozenset({2, 3})
MAX_GGUF_KV_COUNT = 8_192
MAX_GGUF_TENSORS = 100_000
MAX_GGUF_KEY_BYTES = 512
MAX_GGUF_STRING_BYTES = 65_536
MAX_CHAT_TEMPLATE_BYTES = 262_144
MAX_SKIP_STRING_BYTES = 1_048_576
MAX_SKIP_ARRAY_LEN = 2_000_000
MAX_SMALL_ARRAY_LEN = 4_096
MAX_ARRAY_DEPTH = 4
MAX_TENSOR_DIMS = 8
MAX_ARCH_INT = 1 << 24

# GGUF metadata value type IDs (gguf_metadata_value_type)
_TYPE_UINT8 = 0
_TYPE_INT8 = 1
_TYPE_UINT16 = 2
_TYPE_INT16 = 3
_TYPE_UINT32 = 4
_TYPE_INT32 = 5
_TYPE_FLOAT32 = 6
_TYPE_BOOL = 7
_TYPE_STRING = 8
_TYPE_ARRAY = 9
_TYPE_UINT64 = 10
_TYPE_INT64 = 11
_TYPE_FLOAT64 = 12

_SCALAR_SPECS: dict[int, tuple[str, int]] = {
    _TYPE_UINT8: ("B", 1),
    _TYPE_INT8: ("b", 1),
    _TYPE_UINT16: ("H", 2),
    _TYPE_INT16: ("h", 2),
    _TYPE_UINT32: ("I", 4),
    _TYPE_INT32: ("i", 4),
    _TYPE_FLOAT32: ("f", 4),
    _TYPE_BOOL: ("B", 1),
    _TYPE_UINT64: ("Q", 8),
    _TYPE_INT64: ("q", 8),
    _TYPE_FLOAT64: ("d", 8),
}

# GGML tensor type ID -> (block_elements, block_bytes).
# Matches ggml/src/ggml.c type_traits so exact on-disk weight bytes are computed without
# touching the tensor payload.
GGML_TYPE_BLOCK_SIZES: dict[int, tuple[int, int]] = {
    0: (1, 4),  # F32
    1: (1, 2),  # F16
    2: (32, 18),  # Q4_0
    3: (32, 20),  # Q4_1
    6: (32, 22),  # Q5_0
    7: (32, 24),  # Q5_1
    8: (32, 34),  # Q8_0
    9: (32, 36),  # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),  # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),  # I8
    25: (1, 2),  # I16
    26: (1, 4),  # I32
    27: (1, 8),  # I64
    28: (1, 8),  # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),  # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),  # MXFP4
    40: (64, 36),  # NVFP4
    41: (128, 18),  # Q1_0
    42: (64, 18),  # Q2_0
    43: (1, 1),  # F8_E4M3
    143: (128, 28),  # PTQ1_0
}

# Standard llama.cpp general.file_type names.
GGUF_FILE_TYPES: dict[int, str] = {
    0: "fp32",
    1: "fp16",
    2: "q4_0",
    3: "q4_1",
    7: "q8_0",
    8: "q5_0",
    9: "q5_1",
    10: "q2_k",
    11: "q3_k_s",
    12: "q3_k_m",
    13: "q3_k_l",
    14: "q4_k_s",
    15: "q4_k_m",
    16: "q5_k_s",
    17: "q5_k_m",
    18: "q6_k",
    19: "iq2_xxs",
    20: "iq2_xs",
    21: "q2_k_s",
    22: "iq3_xs",
    23: "iq3_xxs",
    24: "iq1_s",
    25: "iq4_nl",
    26: "iq3_s",
    27: "iq3_m",
    28: "iq2_s",
    29: "iq2_m",
    30: "iq4_xs",
    31: "iq1_m",
    32: "bf16",
    36: "tq1_0",
    37: "tq2_0",
    38: "mxfp4",
    39: "nvfp4",
    40: "q1_0",
    41: "q2_0",
    42: "f8_e4m3",
    143: "ptq1_0",
}

# Architecture metadata suffixes we capture; all other keys are skipped in O(1).
_CAPTURE_EXACT_KEYS = frozenset(
    {
        "general.architecture",
        "general.name",
        "general.file_type",
        "general.alignment",
        "split.count",
        "split.no",
        "split.tensors.count",
    }
)
_CAPTURE_ARCH_SUFFIXES = (
    ".block_count",
    ".context_length",
    ".embedding_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".expert_count",
    ".expert_used_count",
    ".expert_shared_count",
    ".ssm.conv_kernel",
    ".ssm.state_size",
    ".ssm.inner_size",
    ".ssm.group_count",
    ".full_attention_interval",
)

# Linear-time read-only heuristics for supply-chain prompt-injection in chat_template
# (HN #51063052). Bounded character classes guarantee O(n) runtime even on 256 KiB inputs.
_UNICODE_TAGS_RE = re.compile("[\U000e0000-\U000e007f\U000e0100-\U000e01ef]")
_BIDI_OVERRIDE_RE = re.compile("[\u202a-\u202e\u2066-\u2069]")
_PROMPT_INJECT_RE = re.compile(
    r"(?i)(?:ignore\s+(?:all\s+)?previous\s+instructions|"
    r"disregard\s+(?:all\s+)?(?:prior|previous)\s+instructions|"
    r"override\s+system\s+prompt|"
    r"exfiltrate\s+(?:secrets?|credentials?|env|ssh))"
)
_SHELL_PIPE_RE = re.compile(
    r"(?i)(?:(?:curl|wget)\s+[^\n|]{1,160}\|\s*(?:sh|bash|zsh)\b|"
    r"\birm\s+[^\n|]{1,160}\|\s*iex\b|"
    r"\biex\s*\(\s*(?:iwr|irm|invoke-webrequest|invoke-restmethod)\b|"
    r"\bpowershell(?:\.exe)?\s+[^\n]{0,80}-enc(?:odedcommand)?\b)"
)

_EXPERT_TENSOR_RE = re.compile(r"(?:^|\.)(?:ffn_[^.]*_exps|experts)\.")


def _err(shown: str, detail: str) -> ValidationError:
    return ValidationError(f"GGUF model file '{shown}': {detail} [VS-E106]")


def _read_exact(fh: BinaryIO, n: int, shown: str) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise _err(shown, "unexpected end of file while reading GGUF header")
    return data


def _skip_bytes(fh: BinaryIO, n: int, file_size: int, shown: str) -> None:
    if n < 0:
        raise _err(shown, "negative length in GGUF header")
    pos = fh.tell()
    if n > file_size - pos:
        raise _err(shown, "truncated metadata payload (length exceeds file size)")
    fh.seek(n, os.SEEK_CUR)


def _read_u32(fh: BinaryIO, endian: str, shown: str) -> int:
    val: int = struct.unpack(f"{endian}I", _read_exact(fh, 4, shown))[0]
    return val


def _read_u64(fh: BinaryIO, endian: str, shown: str) -> int:
    val: int = struct.unpack(f"{endian}Q", _read_exact(fh, 8, shown))[0]
    return val


def _read_string(fh: BinaryIO, endian: str, file_size: int, max_len: int, shown: str) -> str:
    str_len = _read_u64(fh, endian, shown)
    if str_len > max_len:
        raise _err(shown, f"string length {str_len:,} exceeds safety cap ({max_len:,} bytes)")
    if str_len > file_size - fh.tell():
        raise _err(shown, "truncated string in GGUF metadata")
    raw = _read_exact(fh, str_len, shown)
    return raw.decode("utf-8", errors="replace")


def _skip_string(fh: BinaryIO, endian: str, file_size: int, shown: str) -> None:
    str_len = _read_u64(fh, endian, shown)
    if str_len > MAX_SKIP_STRING_BYTES:
        raise _err(
            shown,
            f"skipped string length {str_len:,} exceeds safety cap ({MAX_SKIP_STRING_BYTES:,} B)",
        )
    _skip_bytes(fh, str_len, file_size, shown)


def _read_scalar(fh: BinaryIO, vtype: int, endian: str, shown: str) -> int | float | bool:
    fmt, size = _SCALAR_SPECS[vtype]
    raw = _read_exact(fh, size, shown)
    val = struct.unpack(f"{endian}{fmt}", raw)[0]
    if vtype == _TYPE_BOOL:
        return bool(val)
    if isinstance(val, (int, float)):
        return val
    return int(val)


def _skip_value(
    fh: BinaryIO,
    vtype: int,
    endian: str,
    file_size: int,
    shown: str,
    *,
    depth: int = 0,
) -> None:
    if depth > MAX_ARRAY_DEPTH:
        raise _err(shown, "GGUF metadata array nesting exceeds safety limit")
    if vtype in _SCALAR_SPECS:
        _, size = _SCALAR_SPECS[vtype]
        _skip_bytes(fh, size, file_size, shown)
        return
    if vtype == _TYPE_STRING:
        _skip_string(fh, endian, file_size, shown)
        return
    if vtype == _TYPE_ARRAY:
        elem_type = _read_u32(fh, endian, shown)
        count = _read_u64(fh, endian, shown)
        if count > MAX_SKIP_ARRAY_LEN:
            raise _err(
                shown,
                f"metadata array length {count:,} exceeds safety cap ({MAX_SKIP_ARRAY_LEN:,})",
            )
        if elem_type in _SCALAR_SPECS:
            _, elem_size = _SCALAR_SPECS[elem_type]
            _skip_bytes(fh, count * elem_size, file_size, shown)
            return
        if elem_type == _TYPE_STRING:
            for _ in range(count):
                _skip_string(fh, endian, file_size, shown)
            return
        if elem_type == _TYPE_ARRAY:
            for _ in range(count):
                _skip_value(fh, _TYPE_ARRAY, endian, file_size, shown, depth=depth + 1)
            return
        raise _err(shown, f"unknown GGUF array element type {elem_type}")
    raise _err(shown, f"unknown GGUF metadata value type {vtype}")


def _is_chat_template_key(key: str) -> bool:
    """Default template or a named variant (llama.cpp uses `.tool_use` for tool calls)."""
    return key == "tokenizer.chat_template" or key.startswith("tokenizer.chat_template.")


def _should_capture_key(key: str) -> bool:
    if key in _CAPTURE_EXACT_KEYS:
        return True
    return any(key.endswith(suffix) for suffix in _CAPTURE_ARCH_SUFFIXES)


def inspect_chat_template(template: str) -> tuple[str, ...]:
    """Read-only linear-time inspection of GGUF chat_template for hijack/injection markers."""
    reasons: list[str] = []
    if _UNICODE_TAGS_RE.search(template):
        reasons.append("hidden-unicode-tags")
    if _BIDI_OVERRIDE_RE.search(template):
        reasons.append("bidi-override-controls")
    if _PROMPT_INJECT_RE.search(template):
        reasons.append("prompt-injection-directive")
    if _SHELL_PIPE_RE.search(template):
        reasons.append("shell-download-exec")
    return tuple(reasons)


def _as_positive_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if 0 < value <= MAX_ARCH_INT:
        return value
    return None


def load_gguf_architecture(
    path: Path,
    shown: str,
    *,
    params_override: float | None = None,
) -> ModelArchitecture:
    """Parse a GGUF v2/v3 file header and tensor descriptors into a ModelArchitecture."""
    try:
        fh = path.open("rb")
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ValidationError(f"Cannot read GGUF file '{shown}': {reason}. [VS-E108]") from None

    with fh:
        file_size = os.fstat(fh.fileno()).st_size
        magic = fh.read(4)
        if magic != GGUF_MAGIC:
            raise _err(shown, "not a GGUF file (missing 'GGUF' magic header)")

        ver_raw = _read_exact(fh, 4, shown)
        ver_le = struct.unpack("<I", ver_raw)[0]
        ver_be = struct.unpack(">I", ver_raw)[0]
        if ver_le in SUPPORTED_GGUF_VERSIONS:
            endian = "<"
            endian_name = "little"
            version = int(ver_le)
        elif ver_be in SUPPORTED_GGUF_VERSIONS:
            endian = ">"
            endian_name = "big"
            version = int(ver_be)
        else:
            raise _err(shown, f"unsupported GGUF version ({ver_le}); supported versions: 2, 3")

        tensor_count = _read_u64(fh, endian, shown)
        kv_count = _read_u64(fh, endian, shown)

        if tensor_count > MAX_GGUF_TENSORS:
            raise _err(
                shown,
                f"tensor count {tensor_count:,} exceeds safety cap ({MAX_GGUF_TENSORS:,})",
            )
        if kv_count > MAX_GGUF_KV_COUNT:
            raise _err(
                shown,
                f"metadata KV count {kv_count:,} exceeds safety cap ({MAX_GGUF_KV_COUNT:,})",
            )

        meta: dict[str, object] = {}
        has_chat_template = False
        suspicious_reasons: list[str] = []

        for _ in range(kv_count):
            key = _read_string(fh, endian, file_size, MAX_GGUF_KEY_BYTES, shown)
            vtype = _read_u32(fh, endian, shown)

            if vtype == _TYPE_STRING and _is_chat_template_key(key):
                has_chat_template = True
                str_len = _read_u64(fh, endian, shown)
                if str_len > file_size - fh.tell():
                    raise _err(shown, "truncated chat_template in GGUF metadata")
                template_bytes = _read_exact(fh, min(str_len, MAX_CHAT_TEMPLATE_BYTES), shown)
                template_text = template_bytes.decode("utf-8", errors="replace")
                found = list(inspect_chat_template(template_text))
                if str_len > MAX_CHAT_TEMPLATE_BYTES:
                    # Real templates are far smaller; padding must not switch the check off.
                    found.append("oversized-template")
                    _skip_bytes(fh, str_len - MAX_CHAT_TEMPLATE_BYTES, file_size, shown)
                suspicious_reasons.extend(r for r in found if r not in suspicious_reasons)
                continue

            if not _should_capture_key(key):
                _skip_value(fh, vtype, endian, file_size, shown)
                continue

            if vtype in _SCALAR_SPECS:
                meta[key] = _read_scalar(fh, vtype, endian, shown)
            elif vtype == _TYPE_STRING:
                meta[key] = _read_string(fh, endian, file_size, MAX_GGUF_STRING_BYTES, shown)
            elif vtype == _TYPE_ARRAY:
                elem_type = _read_u32(fh, endian, shown)
                count = _read_u64(fh, endian, shown)
                if elem_type in _SCALAR_SPECS and count <= MAX_SMALL_ARRAY_LEN:
                    fmt, size = _SCALAR_SPECS[elem_type]
                    total_bytes = count * size
                    if total_bytes > file_size - fh.tell():
                        raise _err(shown, "truncated metadata array in GGUF header")
                    raw_arr = _read_exact(fh, total_bytes, shown)
                    if elem_type == _TYPE_BOOL:
                        meta[key] = [
                            bool(x) for x in struct.unpack(f"{endian}{count}{fmt}", raw_arr)
                        ]
                    else:
                        meta[key] = list(struct.unpack(f"{endian}{count}{fmt}", raw_arr))
                else:
                    # Skip oversized or non-scalar arrays without loading into memory.
                    if count > MAX_SKIP_ARRAY_LEN:
                        raise _err(
                            shown,
                            f"metadata array length {count:,} exceeds safety cap",
                        )
                    if elem_type in _SCALAR_SPECS:
                        _, elem_size = _SCALAR_SPECS[elem_type]
                        _skip_bytes(fh, count * elem_size, file_size, shown)
                    elif elem_type == _TYPE_STRING:
                        for _ in range(count):
                            _skip_string(fh, endian, file_size, shown)
                    elif elem_type == _TYPE_ARRAY:
                        for _ in range(count):
                            _skip_value(fh, _TYPE_ARRAY, endian, file_size, shown, depth=1)
                    else:
                        raise _err(shown, f"unknown GGUF array element type {elem_type}")
            else:
                raise _err(shown, f"unknown GGUF metadata value type {vtype}")

        # Parse tensor descriptors (never reading tensor payload bytes).
        total_params = 0
        exact_weight_bytes = 0
        expert_params = 0
        expert_weight_bytes = 0
        last_offset = 0
        unknown_type_seen = False

        for _ in range(tensor_count):
            t_name = _read_string(fh, endian, file_size, MAX_GGUF_KEY_BYTES, shown)
            n_dims = _read_u32(fh, endian, shown)
            if n_dims == 0 or n_dims > MAX_TENSOR_DIMS:
                raise _err(shown, f"invalid tensor dimension count ({n_dims})")
            dims_raw = _read_exact(fh, n_dims * 8, shown)
            dims = struct.unpack(f"{endian}{n_dims}Q", dims_raw)
            ggml_type = _read_u32(fh, endian, shown)
            last_offset = max(last_offset, _read_u64(fh, endian, shown))

            n_elem = 1
            for d in dims:
                if d == 0 or d > (1 << 40):
                    raise _err(shown, f"invalid tensor dimension size ({d})")
                n_elem *= d
            total_params += n_elem
            is_expert = _EXPERT_TENSOR_RE.search(t_name) is not None
            if is_expert:
                expert_params += n_elem

            block_spec = GGML_TYPE_BLOCK_SIZES.get(ggml_type)
            if block_spec is not None:
                block_elems, block_bytes = block_spec
                tensor_bytes = -(-n_elem // block_elems) * block_bytes
                exact_weight_bytes += tensor_bytes
                if is_expert:
                    expert_weight_bytes += tensor_bytes
            else:
                unknown_type_seen = True

        alignment_raw = meta.get("general.alignment", 32)
        alignment = (
            alignment_raw
            if isinstance(alignment_raw, int)
            and not isinstance(alignment_raw, bool)
            and alignment_raw > 0
            and (alignment_raw & (alignment_raw - 1)) == 0
            else 32
        )
        end_of_header = fh.tell()
        data_offset = ((end_of_header + alignment - 1) // alignment) * alignment
        weights_known = True
        if unknown_type_seen or exact_weight_bytes == 0:
            # Only the payload itself can size an unknown tensor type, so it has to be there:
            # a header-only or partly downloaded file would silently under-estimate.
            payload_bytes = max(0, file_size - data_offset)
            weights_known = payload_bytes > last_offset
            exact_weight_bytes = payload_bytes if weights_known else 0
            expert_weight_bytes = 0

    # Multi-part GGUF split position; only the first shard carries the model metadata.
    split_count_raw = meta.get("split.count", 1)
    split_count = (
        split_count_raw
        if isinstance(split_count_raw, int)
        and not isinstance(split_count_raw, bool)
        and split_count_raw > 0
        else 1
    )
    split_index_raw = meta.get("split.no", 0)
    split_index = (
        split_index_raw
        if isinstance(split_index_raw, int)
        and not isinstance(split_index_raw, bool)
        and split_index_raw >= 0
        else 0
    )

    # Extract architecture parameters from GGUF metadata.
    arch_raw = meta.get("general.architecture")
    if not isinstance(arch_raw, str) or not arch_raw.strip():
        if split_count > 1:
            raise _err(
                shown,
                f"shard {split_index + 1} of {split_count} carries no model metadata; "
                f"pass the first shard (...-00001-of-{split_count:05d}.gguf)",
            )
        raise _err(shown, "missing required 'general.architecture' metadata key")
    arch_key = arch_raw.strip()
    arch_label = sanitize_label(arch_key, max_chars=80)  # untrusted: bounded, no control chars

    num_layers = _as_positive_int(meta.get(f"{arch_key}.block_count"))
    if num_layers is None:
        raise _err(shown, f"missing required '{arch_label}.block_count' metadata key")

    num_heads = _as_positive_int(meta.get(f"{arch_key}.attention.head_count"))
    if num_heads is None:
        raise _err(shown, f"missing required '{arch_label}.attention.head_count' metadata key")

    kv_raw = meta.get(f"{arch_key}.attention.head_count_kv")
    per_layer_kv_layers: int | None = None
    if isinstance(kv_raw, list):
        positive_kv = [
            int(v) for v in kv_raw if isinstance(v, int) and not isinstance(v, bool) and v > 0
        ]
        if positive_kv:
            num_kv_heads = max(positive_kv)
            if len(kv_raw) == num_layers and len(positive_kv) < num_layers:
                per_layer_kv_layers = len(positive_kv)
        else:
            num_kv_heads = num_heads
    else:
        parsed_kv = _as_positive_int(kv_raw)
        num_kv_heads = parsed_kv if parsed_kv is not None else num_heads
    if num_kv_heads > num_heads:
        raise _err(
            shown,
            f"attention.head_count_kv ({num_kv_heads}) cannot exceed head_count ({num_heads})",
        )

    key_len = _as_positive_int(meta.get(f"{arch_key}.attention.key_length"))
    val_len = _as_positive_int(meta.get(f"{arch_key}.attention.value_length"))
    embed_len = _as_positive_int(meta.get(f"{arch_key}.embedding_length"))
    if key_len is not None or val_len is not None:
        head_dim = max(key_len or 0, val_len or 0)
    elif embed_len is not None and embed_len >= num_heads and embed_len % num_heads == 0:
        head_dim = embed_len // num_heads
    else:
        raise _err(
            shown,
            f"cannot derive head_dim (provide '{arch_label}.attention.key_length' "
            f"or '{arch_label}.embedding_length')",
        )

    max_context = _as_positive_int(meta.get(f"{arch_key}.context_length"))

    # Parameter count: explicit --params override or exact tensor sum.
    if params_override is not None:
        if not math.isfinite(params_override) or params_override <= 0.0:
            raise ValidationError("params_override must be a finite positive number.")
        params_billions = params_override
    elif total_params > 0:
        params_billions = total_params / 1_000_000_000
    else:
        raise _err(
            shown,
            "GGUF file reports zero tensor parameters; pass --params <billions>",
        )

    notes: list[Diagnostic] = []

    # Supply-chain chat_template warning (VS-W106) — never leaks template contents.
    if suspicious_reasons:
        notes.append(
            Diagnostic(
                "VS-W106",
                "GGUF chat_template metadata contains suspicious prompt-injection or "
                f"shell-execution markers ({', '.join(suspicious_reasons)}); inspect "
                "before trusting with local coding agents",
            )
        )

    # Multi-part GGUF split awareness (VS-W108).
    if split_count > 1:
        notes.append(
            Diagnostic(
                "VS-W108",
                f"GGUF file is shard {split_index + 1} of {split_count}; exact weight bytes "
                "reflect this shard only (pass --params and -w for full-model sizing)",
            )
        )

    # Optional MoE metadata from GGUF.
    moe: MoESpec | None = None
    expert_count = _as_positive_int(meta.get(f"{arch_key}.expert_count"))
    if expert_count is not None and expert_count > 1:
        used = _as_positive_int(meta.get(f"{arch_key}.expert_used_count")) or 1
        used = min(used, expert_count)
        shared_raw = meta.get(f"{arch_key}.expert_shared_count", 0)
        shared = (
            shared_raw
            if isinstance(shared_raw, int) and not isinstance(shared_raw, bool) and shared_raw >= 0
            else 0
        )
        expert_b = (
            expert_params / 1_000_000_000 if expert_params > 0 else round(params_billions * 0.85, 6)
        )
        moe = MoESpec(
            num_experts=expert_count,
            experts_per_token=used,
            shared_experts=shared,
            moe_layers=num_layers,
            expert_params_billions=min(expert_b, params_billions),
        )

    # Optional Hybrid SSM/attention layout from GGUF.
    hybrid: HybridLayout | None = None
    ssm_conv = _as_positive_int(meta.get(f"{arch_key}.ssm.conv_kernel"))
    ssm_state = _as_positive_int(meta.get(f"{arch_key}.ssm.state_size"))
    ssm_inner = _as_positive_int(meta.get(f"{arch_key}.ssm.inner_size"))
    full_interval = _as_positive_int(meta.get(f"{arch_key}.full_attention_interval"))
    if ssm_conv is not None and ssm_state is not None:
        if per_layer_kv_layers is not None:
            kv_layers = per_layer_kv_layers
        elif full_interval is not None and full_interval > 1:
            kv_layers = max(1, num_layers // full_interval)
        else:
            kv_layers = 0
        recurrent_layers = num_layers - kv_layers
        if kv_layers > 0 and recurrent_layers > 0:
            d_inner = ssm_inner or embed_len or (num_heads * head_dim)
            # f32 recurrent state per SSM layer
            per_layer_bytes = (d_inner * ssm_state + d_inner * max(ssm_conv - 1, 0)) * 4
            hybrid = HybridLayout(
                kv_layers=kv_layers,
                recurrent_layers=recurrent_layers,
                recurrent_state_bytes_per_seq=recurrent_layers * per_layer_bytes,
            )

    file_type_raw = meta.get("general.file_type")
    file_type = (
        file_type_raw
        if isinstance(file_type_raw, int)
        and not isinstance(file_type_raw, bool)
        and file_type_raw >= 0
        else None
    )
    file_type_name = (
        GGUF_FILE_TYPES.get(file_type, f"ftype_{file_type}") if file_type is not None else None
    )

    general_name = meta.get("general.name")
    display_raw = (
        general_name
        if isinstance(general_name, str) and general_name.strip()
        else f"{path.stem} ({arch_key})"
    )

    gguf_info = GgufInfo(
        version=version,
        endian=endian_name,
        architecture=arch_label,
        file_type=file_type,
        file_type_name=file_type_name,
        tensor_count=tensor_count,
        total_params=total_params,
        exact_weight_bytes=exact_weight_bytes,
        data_offset=data_offset,
        split_count=split_count,
        split_index=split_index,
        has_chat_template=has_chat_template,
        suspicious_chat_template=bool(suspicious_reasons),
        expert_weight_bytes=expert_weight_bytes,
        weights_known=weights_known,
        params_known=split_count == 1 or params_override is not None,
    )

    return ModelArchitecture(
        name=sanitize_label(path.stem),
        display_name=sanitize_label(display_raw),
        params_billions=params_billions,
        num_layers=num_layers,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_context=max_context,
        source=sanitize_label(redact_path(str(path)), max_chars=400),
        hybrid=hybrid,
        moe=moe,
        notes=tuple(notes),
        gguf=gguf_info,
    )
