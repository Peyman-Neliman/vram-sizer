"""Deterministic terminal table and JSON formatters for vram-sizer."""

from __future__ import annotations

import json
from typing import Any

from vram_sizer.models import MatrixRow, ModelArchitecture, VramBreakdown


def _breakdown_dict(b: VramBreakdown) -> dict[str, Any]:
    out: dict[str, Any] = {
        "model": b.model_name,
        "display_name": b.display_name,
        "params_billions": b.params_billions,
        "weight_quant": b.weight_quant,
        "kv_quant": b.kv_quant,
        "context_length": b.context_length,
        "batch_size": b.batch_size,
        "kv_bytes_per_token": b.kv_bytes_per_token,
        "bytes": {
            "weights": b.weight_bytes,
            "kv_cache": b.kv_cache_bytes,
            "cuda_overhead": b.cuda_overhead_bytes,
            "total": b.total_bytes,
        },
        "mib": {
            "weights": round(b.weight_mib, 2),
            "kv_cache": round(b.kv_cache_mib, 2),
            "cuda_overhead": round(b.cuda_overhead_mib, 2),
            "total": round(b.total_mib, 2),
        },
        "gib": {
            "weights": round(b.weight_gib, 3),
            "kv_cache": round(b.kv_cache_gib, 3),
            "cuda_overhead": round(b.cuda_overhead_gib, 3),
            "total": round(b.total_gib, 3),
        },
    }
    if b.vram_limit_gib is not None:
        out["vram_limit_gib"] = b.vram_limit_gib
        out["fits"] = b.fits
        out["headroom_gib"] = round(b.headroom_gib, 3) if b.headroom_gib is not None else None
        out["max_safe_context"] = b.max_safe_context
    return out


def render_eval_table(b: VramBreakdown, *, tool_version: str) -> str:
    """Render a crisp single-configuration VRAM breakdown table."""
    lines = [
        f"vram-sizer v{tool_version} | model={b.model_name} ({b.params_billions:.2f}B) | "
        f"weights={b.weight_quant} | kv={b.kv_quant} | ctx={b.context_length:,} | "
        f"batch={b.batch_size}",
        "-" * 74,
        f"{'COMPONENT':<24}  {'GIB':>10}  {'MIB':>12}  {'BYTES':>18}",
        "-" * 74,
        f"{'Model weights':<24}  {b.weight_gib:>10.2f}  {b.weight_mib:>12.1f}  "
        f"{b.weight_bytes:>18,}",
        f"{'KV-cache':<24}  {b.kv_cache_gib:>10.2f}  {b.kv_cache_mib:>12.1f}  "
        f"{b.kv_cache_bytes:>18,}",
        f"{'CUDA/runtime overhead':<24}  {b.cuda_overhead_gib:>10.2f}  "
        f"{b.cuda_overhead_mib:>12.1f}  {b.cuda_overhead_bytes:>18,}",
        "-" * 74,
        f"{'TOTAL MINIMUM VRAM':<24}  {b.total_gib:>10.2f}  {b.total_mib:>12.1f}  "
        f"{b.total_bytes:>18,}",
        "-" * 74,
        f"KV-cache rate: {b.kv_bytes_per_token:,} B/token "
        f"({b.kv_bytes_per_token / 1024.0:.1f} KiB/token)",
    ]
    if b.vram_limit_gib is not None and b.headroom_gib is not None:
        status = "FITS" if b.fits else "OOM_RISK"
        lines.append(
            f"Limit check ({b.vram_limit_gib:.2f} GiB): {status} | "
            f"headroom={b.headroom_gib:+.2f} GiB | "
            f"max_safe_context={b.max_safe_context:,}"
            if b.max_safe_context is not None
            else f"Limit check ({b.vram_limit_gib:.2f} GiB): {status}"
        )
    return "\n".join(lines)


def render_eval_json(b: VramBreakdown, *, tool_version: str) -> str:
    """Render deterministic schema-versioned JSON for `eval`."""
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "tool": "vram-sizer",
        "tool_version": tool_version,
        "command": "eval",
        "result": _breakdown_dict(b),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def render_matrix_table(
    rows: tuple[MatrixRow, ...],
    *,
    tool_version: str,
) -> str:
    """Render a multi-context scaling matrix table."""
    first = rows[0].breakdown
    limit_str = f" | limit={first.vram_limit_gib:.2f} GiB" if first.vram_limit_gib else ""
    lines = [
        f"vram-sizer v{tool_version} | model={first.model_name} ({first.params_billions:.2f}B) | "
        f"weights={first.weight_quant} | kv={first.kv_quant} | batch={first.batch_size}{limit_str}",
    ]

    has_limit = first.vram_limit_gib is not None
    if has_limit:
        header = (
            f"{'CONTEXT':>10}  {'WEIGHTS':>9}  {'KV-CACHE':>9}  "
            f"{'OVERHEAD':>9}  {'TOTAL GiB':>10}  {'HEADROOM':>10}  STATUS"
        )
    else:
        header = (
            f"{'CONTEXT':>10}  {'WEIGHTS':>9}  {'KV-CACHE':>9}  {'OVERHEAD':>9}  {'TOTAL GiB':>10}"
        )

    sep = "-" * max(len(header), 74)
    lines.extend([sep, header, sep])

    for row in rows:
        b = row.breakdown
        base = (
            f"{b.context_length:>10,}  {b.weight_gib:>8.2f}G  {b.kv_cache_gib:>8.2f}G  "
            f"{b.cuda_overhead_gib:>8.2f}G  {b.total_gib:>9.2f}G"
        )
        if has_limit and b.headroom_gib is not None:
            status = "FITS" if b.fits else "OOM"
            lines.append(f"{base}  {b.headroom_gib:>+9.2f}G  {status}")
        else:
            lines.append(base)

    lines.append(sep)
    if has_limit and first.max_safe_context is not None:
        fitting = [r.context_length for r in rows if r.breakdown.fits]
        best = f"{max(fitting):,}" if fitting else "none in range"
        lines.append(
            f"Max safe context at {first.vram_limit_gib:.2f} GiB: "
            f"{first.max_safe_context:,} tokens (largest fitting row: {best})"
        )
    return "\n".join(lines)


def render_matrix_json(
    rows: tuple[MatrixRow, ...],
    *,
    tool_version: str,
) -> str:
    """Render deterministic schema-versioned JSON for `matrix`."""
    first = rows[0].breakdown
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "tool": "vram-sizer",
        "tool_version": tool_version,
        "command": "matrix",
        "model": first.model_name,
        "display_name": first.display_name,
        "weight_quant": first.weight_quant,
        "kv_quant": first.kv_quant,
        "batch_size": first.batch_size,
        "vram_limit_gib": first.vram_limit_gib,
        "max_safe_context": first.max_safe_context,
        "rows": [_breakdown_dict(r.breakdown) for r in rows],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def render_presets_table(presets: tuple[ModelArchitecture, ...]) -> str:
    """Render built-in model presets as an aligned ASCII table."""
    name_w = max(len("PRESET"), *(len(p.name) for p in presets))
    header = (
        f"{'PRESET':<{name_w}}  {'PARAMS':>7}  {'LAYERS':>6}  "
        f"{'KV_HEADS':>8}  {'HEAD_DIM':>8}  {'MAX_CTX':>9}  MODEL"
    )
    sep = "-" * max(len(header), 74)
    lines = [header, sep]
    for p in presets:
        ctx_str = f"{p.max_context:,}" if p.max_context else "-"
        lines.append(
            f"{p.name:<{name_w}}  {p.params_billions:>6.2f}B  {p.num_layers:>6}  "
            f"{p.num_kv_heads:>8}  {p.head_dim:>8}  {ctx_str:>9}  {p.display_name}"
        )
    return "\n".join(lines)


def render_presets_json(presets: tuple[ModelArchitecture, ...]) -> str:
    """Render built-in model presets as JSON."""
    payload = [
        {
            "name": p.name,
            "display_name": p.display_name,
            "params_billions": p.params_billions,
            "num_layers": p.num_layers,
            "num_attention_heads": p.num_attention_heads,
            "num_kv_heads": p.num_kv_heads,
            "head_dim": p.head_dim,
            "max_context": p.max_context,
        }
        for p in presets
    ]
    return json.dumps(payload, indent=2, ensure_ascii=False)
