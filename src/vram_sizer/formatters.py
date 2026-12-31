"""Deterministic terminal table and JSON formatters for vram-sizer."""

from __future__ import annotations

import json
from typing import Any

from vram_sizer.models import GIB, MIB, MatrixRow, ModelArchitecture, VramBreakdown

SCHEMA_VERSION = "1.0"
# 1.1 = 1.0 + an `extensions` object. Emitted only when an estimate cannot be expressed
# faithfully in 1.0 (hybrid/MoE presets, --parallel-slots, expert offload, n-gram table),
# so every v0.1.x invocation keeps producing schema 1.0 byte for byte.
SCHEMA_VERSION_EXTENDED = "1.1"


def _schema_version(b: VramBreakdown) -> str:
    return SCHEMA_VERSION_EXTENDED if b.has_extensions else SCHEMA_VERSION


def _architecture_dict(arch: ModelArchitecture) -> dict[str, Any]:
    out: dict[str, Any] = {"num_layers": arch.num_layers, "kv_layers": arch.kv_layers}
    if arch.hybrid is not None:
        out["recurrent_layers"] = arch.hybrid.recurrent_layers
        out["recurrent_state_bytes_per_sequence"] = arch.hybrid.recurrent_state_bytes_per_seq
        out["indexer_kv_heads"] = arch.hybrid.indexer_kv_heads
        out["indexer_head_dim"] = arch.hybrid.indexer_head_dim
    if arch.moe is not None:
        out["moe"] = {
            "num_experts": arch.moe.num_experts,
            "experts_per_token": arch.moe.experts_per_token,
            "shared_experts": arch.moe.shared_experts,
            "moe_layers": arch.moe.moe_layers,
            "expert_params_billions": round(arch.moe.expert_params_billions, 3),
            "active_expert_params_billions": round(arch.moe.active_expert_params_billions, 3),
            "active_params_billions": arch.moe.active_params_billions,
        }
    if arch.host_params_billions > 0.0:
        out["host_params_billions"] = round(arch.host_params_billions, 3)
    if arch.revision is not None:
        out["revision"] = arch.revision
    return out


def _extensions_dict(b: VramBreakdown) -> dict[str, Any]:
    arch = b.architecture
    ext: dict[str, Any] = {}
    if arch is not None:
        ext["architecture"] = _architecture_dict(arch)
    ngram: str | None = None
    if arch is not None and arch.host_params_billions > 0.0:
        ngram = "gpu" if b.ngram_on_gpu else "host"
    ext["memory"] = {
        "sequences": b.sequences,
        "attention_kv_bytes_per_token": b.kv_bytes_per_token - b.indexer_kv_bytes_per_token,
        "indexer_kv_bytes_per_token": b.indexer_kv_bytes_per_token,
        "attention_kv_bytes": b.attention_kv_bytes,
        "recurrent_state_bytes": b.recurrent_state_bytes,
        "cpu_moe_layers": b.cpu_moe_layers,
        "offloaded_expert_bytes": b.offloaded_expert_bytes,
        "ngram_table": ngram,
        "ngram_table_bytes": b.ngram_table_bytes,
        "host_bytes": b.host_bytes,
    }
    if b.parallel_slots is not None:
        per_slot = (
            b.context_length // b.parallel_slots if b.context_scope == "total" else b.context_length
        )
        ext["parallel"] = {
            "slots": b.parallel_slots,
            "context_scope": b.context_scope,
            "context_per_slot": per_slot,
        }
    if arch is not None and arch.gguf is not None:
        g = arch.gguf
        ext["gguf"] = {
            "version": g.version,
            "endian": g.endian,
            "architecture": g.architecture,
            "file_type": g.file_type,
            "file_type_name": g.file_type_name,
            "tensor_count": g.tensor_count,
            "total_params": g.total_params,
            "exact_weight_bytes": g.exact_weight_bytes,
            "data_offset": g.data_offset,
            "split_count": g.split_count,
            "split_index": g.split_index,
            "has_chat_template": g.has_chat_template,
            "suspicious_chat_template": g.suspicious_chat_template,
        }
    if b.gpu_splits:
        ext["gpu_split"] = [
            {
                "gpu_index": gs.gpu_index,
                "limit_gib": gs.limit_gib,
                "layers": gs.layers,
                "weight_bytes": gs.weight_bytes,
                "kv_cache_bytes": gs.kv_cache_bytes,
                "cuda_overhead_bytes": gs.cuda_overhead_bytes,
                "total_bytes": gs.total_bytes,
                "total_gib": round(gs.total_gib, 3),
                "headroom_gib": round(gs.headroom_gib, 3),
                "utilization_pct": round(gs.utilization_pct, 1),
                "fits": gs.fits,
            }
            for gs in b.gpu_splits
        ]
    ext["warnings"] = [{"code": d.code, "message": d.message} for d in b.warnings]
    return ext


def extension_lines(b: VramBreakdown) -> list[str]:
    """Plain-text notes printed under extended estimates (never for v0.1.x-shaped output)."""
    arch = b.architecture
    if arch is None or not b.has_extensions:
        return []
    lines: list[str] = []
    hybrid = arch.hybrid
    if hybrid is not None:
        lines.append(
            f"Hybrid attention: KV-cache in {hybrid.kv_layers} of {arch.num_layers} layers; "
            f"{hybrid.recurrent_layers} recurrent layers keep "
            f"{hybrid.recurrent_state_bytes_per_seq / MIB:.1f} MiB/sequence "
            "(f32, --kv-quant does not apply)"
        )
        detail = (
            f"KV detail: attention {b.kv_bytes_per_token - b.indexer_kv_bytes_per_token:,} B/token"
        )
        if b.indexer_kv_bytes_per_token:
            detail += f" + sparse-attention indexer {b.indexer_kv_bytes_per_token:,} B/token"
        detail += (
            f"; recurrent state {b.recurrent_state_bytes / MIB:.1f} MiB "
            f"for {b.sequences} sequence(s)"
        )
        lines.append(detail)
    moe = arch.moe
    if moe is not None:
        active = (
            f", ~{moe.active_params_billions:.1f}B active"
            if moe.active_params_billions is not None
            else ""
        )
        lines.append(
            f"MoE: {moe.num_experts} experts, {moe.experts_per_token} routed + "
            f"{moe.shared_experts} shared per token{active}; routed-expert weights "
            f"{moe.expert_params_billions:.2f}B"
        )
        if b.cpu_moe_layers:
            lines.append(
                f"Expert offload: routed experts of {b.cpu_moe_layers}/{moe.moe_layers} MoE "
                f"layers in system RAM ({b.offloaded_expert_bytes / GIB:.2f} GiB, not in VRAM)"
            )
        else:
            lines.append(
                "All experts stay in VRAM: active experts change speed, not memory "
                "(offload with --cpu-moe / --n-cpu-moe)"
            )
    if arch.host_params_billions > 0.0:
        table_gib = b.ngram_table_bytes / GIB
        if b.ngram_on_gpu:
            lines.append(
                f"N-gram table: {arch.host_params_billions:.2f}B params counted in VRAM "
                f"({table_gib:.2f} GiB, sized at >= q8_0)"
            )
        else:
            lines.append(
                f"Not in VRAM: n-gram table {arch.host_params_billions:.2f}B params "
                f"(up to {table_gib:.2f} GiB) in host RAM or streamed from disk "
                "(llama.cpp mmap/lazy mode); --ngram-table gpu counts it"
            )
    if b.parallel_slots is not None:
        if b.context_scope == "total":
            lines.append(
                f"Parallel slots: {b.parallel_slots}, context-scope=total: {b.context_length:,} "
                f"tokens shared ({b.context_length // b.parallel_slots:,} per slot if partitioned)"
            )
        else:
            lines.append(
                f"Parallel slots: {b.parallel_slots}, context-scope=per-slot: "
                f"{b.context_length:,} tokens each ({b.context_length * b.parallel_slots:,} total)"
            )
    if arch.gguf is not None:
        g = arch.gguf
        ftype = f", file_type={g.file_type_name}" if g.file_type_name else ""
        shard = f", shard {g.split_index + 1}/{g.split_count}" if g.split_count > 1 else ""
        lines.append(
            f"GGUF v{g.version} ({g.endian}-endian, arch={g.architecture}{ftype}{shard}): "
            f"{g.tensor_count:,} tensors, exact weights {g.exact_weight_bytes / GIB:.2f} GiB"
        )
    if b.gpu_splits:
        total_lim = sum(gs.limit_gib for gs in b.gpu_splits)
        lines.append(f"Multi-GPU plan ({len(b.gpu_splits)} GPUs, total {total_lim:.2f} GiB):")
        for gs in b.gpu_splits:
            status = "FITS" if gs.fits else "OOM_RISK"
            lines.append(
                f"  GPU {gs.gpu_index} ({gs.limit_gib:.2f} GiB): {gs.layers} layers | "
                f"{gs.total_gib:.2f} GiB ({gs.utilization_pct:.1f}%) | "
                f"headroom={gs.headroom_gib:+.2f} GiB | {status}"
            )
    return lines


def _slots_suffix(b: VramBreakdown) -> str:
    if b.parallel_slots is None:
        return ""
    return f" | slots={b.parallel_slots} ({b.context_scope})"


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
    if b.has_extensions:
        out["extensions"] = _extensions_dict(b)
    return out


def render_eval_table(b: VramBreakdown, *, tool_version: str) -> str:
    """Render a crisp single-configuration VRAM breakdown table."""
    lines = [
        f"vram-sizer v{tool_version} | model={b.model_name} ({b.params_billions:.2f}B) | "
        f"weights={b.weight_quant} | kv={b.kv_quant} | ctx={b.context_length:,} | "
        f"batch={b.batch_size}{_slots_suffix(b)}",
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
    lines.extend(extension_lines(b))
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
        "schema_version": _schema_version(b),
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
        f"weights={first.weight_quant} | kv={first.kv_quant} | batch={first.batch_size}"
        f"{_slots_suffix(first)}{limit_str}",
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
    lines.extend(extension_lines(first))
    return "\n".join(lines)


def render_matrix_json(
    rows: tuple[MatrixRow, ...],
    *,
    tool_version: str,
) -> str:
    """Render deterministic schema-versioned JSON for `matrix`."""
    first = rows[0].breakdown
    extended = next((r.breakdown for r in rows if r.breakdown.has_extensions), first)
    payload: dict[str, Any] = {
        "schema_version": _schema_version(extended),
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


def render_presets_table(presets: tuple[ModelArchitecture, ...], *, extended: bool = False) -> str:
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
    if extended:
        notes = [_preset_note(p) for p in presets if p.is_extended]
        if notes:
            lines.extend([sep, *notes])
    return "\n".join(lines)


def _preset_note(p: ModelArchitecture) -> str:
    parts: list[str] = []
    if p.hybrid is not None:
        parts.append(
            f"KV-cache in {p.hybrid.kv_layers}/{p.num_layers} layers, "
            f"{p.hybrid.recurrent_layers} recurrent "
            f"({p.hybrid.recurrent_state_bytes_per_seq / MIB:.1f} MiB/seq)"
        )
    if p.moe is not None:
        parts.append(
            f"MoE {p.moe.num_experts} experts ({p.moe.experts_per_token} routed + "
            f"{p.moe.shared_experts} shared per token)"
        )
    if p.host_params_billions > 0.0:
        parts.append(f"n-gram table {p.host_params_billions:.2f}B host-resident")
    return f"{p.name}: " + "; ".join(parts)


def render_presets_json(presets: tuple[ModelArchitecture, ...], *, extended: bool = False) -> str:
    """Render built-in model presets as JSON (`extended` adds an `extensions` object per row)."""
    payload: list[dict[str, Any]] = []
    for p in presets:
        row: dict[str, Any] = {
            "name": p.name,
            "display_name": p.display_name,
            "params_billions": p.params_billions,
            "num_layers": p.num_layers,
            "num_attention_heads": p.num_attention_heads,
            "num_kv_heads": p.num_kv_heads,
            "head_dim": p.head_dim,
            "max_context": p.max_context,
        }
        if extended:
            row["extensions"] = _architecture_dict(p)
        payload.append(row)
    return json.dumps(payload, indent=2, ensure_ascii=False)
