"""Unit tests verifying exact deterministic VRAM and KV-cache formulas."""

from __future__ import annotations

from pathlib import Path

import pytest

from vram_sizer.estimator import (
    KV_BYTES_PER_ELEMENT,
    WEIGHT_BYTES_PER_PARAM,
    calculate_vram,
    evaluate_matrix,
    generate_context_steps,
    list_presets,
    load_architecture,
    load_preset,
)
from vram_sizer.models import GIB, MIB

FIXTURES = Path(__file__).parent / "fixtures"


def test_llama_3_8b_exact_manual_math_4k_and_32k() -> None:
    arch = load_preset("llama-3-8b")
    assert arch.num_layers == 32
    assert arch.num_kv_heads == 8
    assert arch.head_dim == 128

    # Llama-3-8B @ 4096 ctx, fp16 weights (2.0 B/p), fp16 KV (2.0 B/el), 1024 MiB overhead:
    # M_weight = 8.03 * 1e9 * 2.0 = 16,060,000,000 bytes
    # KV/token = 2 * 32 * 8 * 128 * 2.0 = 131,072 bytes (128 KiB/token)
    # M_kv     = 4096 * 1 * 131,072 = 536,870,912 bytes (512 MiB = 0.5 GiB)
    # Overhead = 1024 * 1024^2 = 1,073,741,824 bytes (1.0 GiB)
    res_4k = calculate_vram(
        arch,
        context_length=4096,
        batch_size=1,
        weight_quant="fp16",
        kv_quant="fp16",
        cuda_overhead_mib=1024.0,
    )
    assert res_4k.weight_bytes == 16_060_000_000
    assert res_4k.kv_bytes_per_token == 131_072
    assert res_4k.kv_cache_bytes == 536_870_912
    assert res_4k.cuda_overhead_bytes == 1_073_741_824
    assert res_4k.total_bytes == 17_670_612_736
    assert pytest.approx(res_4k.kv_cache_mib, rel=1e-9) == 512.0
    assert pytest.approx(res_4k.cuda_overhead_gib, rel=1e-9) == 1.0
    assert pytest.approx(res_4k.total_gib, rel=1e-9) == 17_670_612_736 / GIB
    assert res_4k.fits is None
    assert res_4k.headroom_gib is None

    # Same model @ 32768 ctx, q4_k_m (0.6130 B/p), q8_0 KV (1.0625 B/el), batch=2, 12 GiB
    res_32k = calculate_vram(
        arch,
        context_length=32768,
        batch_size=2,
        weight_quant="q4_k_m",
        kv_quant="q8_0",
        cuda_overhead_mib=1024.0,
        vram_limit_gib=12.0,
    )
    assert res_32k.weight_bytes == round(8.03 * 1_000_000_000 * 0.6130)
    assert res_32k.kv_bytes_per_token == 69_632  # 65,536 el * 1.0625
    assert res_32k.kv_cache_bytes == 32768 * 2 * 69_632  # 4.25 GiB (q8_0 block scales)
    assert pytest.approx(res_32k.kv_cache_gib, rel=1e-9) == 4.25
    assert res_32k.fits is True
    assert res_32k.headroom_gib is not None and res_32k.headroom_gib > 0
    assert res_32k.max_safe_context is not None and res_32k.max_safe_context >= 32768


def test_qwen_2_5_32b_exact_math_and_tight_vram_limit() -> None:
    arch = load_preset("qwen-2.5-32b")
    # KV/token (fp16) = 2 * 64 * 8 * 128 * 2 = 262,144 bytes (256 KiB/token)
    # @ 32768 ctx: M_kv = 32768 * 262,144 = 8 GiB
    # @ q4_k_m: M_weight = 32.76e9 * 0.6130 = 20,081,880,000 (~18.70 GiB)
    res = calculate_vram(
        arch,
        context_length=32768,
        weight_quant="q4_k_m",
        kv_quant="fp16",
        cuda_overhead_mib=1024.0,
        vram_limit_gib=24.0,
    )
    assert res.kv_bytes_per_token == 262_144
    assert pytest.approx(res.kv_cache_gib, rel=1e-9) == 8.0
    assert res.fits is False  # ~18.70 + 8.0 + 1.0 = ~27.70 GiB > 24 GiB!
    assert res.headroom_gib is not None and res.headroom_gib < 0
    assert res.max_safe_context is not None
    # At 24 GiB, remaining for KV = 24 - 18.70 - 1.0 = ~4.30 GiB -> ~17,600 tokens
    assert 17_000 < res.max_safe_context < 18_500

    # When weights + overhead alone exceed limit -> max_safe_context == 0
    tiny = calculate_vram(arch, context_length=2048, weight_quant="fp16", vram_limit_gib=12.0)
    assert tiny.fits is False
    assert tiny.max_safe_context == 0


def test_all_quantizations_and_presets_load_cleanly() -> None:
    presets = list_presets()
    assert len(presets) >= 10
    names = {p.name for p in presets}
    assert {"llama-3-8b", "llama-3.3-70b", "qwen-2.5-32b", "deepseek-r1-distill-32b"}.issubset(
        names
    )

    arch = presets[0]
    for wq in WEIGHT_BYTES_PER_PARAM:
        for kq in KV_BYTES_PER_ELEMENT:
            res = calculate_vram(arch, context_length=1024, weight_quant=wq, kv_quant=kq)
            assert res.total_bytes > res.weight_bytes
            assert res.weight_mib == res.weight_bytes / MIB


def test_custom_hf_and_native_json_loading() -> None:
    hf_arch = load_architecture(str(FIXTURES / "custom_hf_config.json"), params_override=7.0)
    assert hf_arch.num_layers == 32
    assert hf_arch.num_kv_heads == 8
    assert hf_arch.head_dim == 128  # 4096 // 32
    assert hf_arch.params_billions == 7.0

    native_arch = load_architecture(str(FIXTURES / "custom_native_model.json"))
    assert native_arch.params_billions == 12.0
    assert "مدل آزمایشی" in native_arch.display_name


def test_matrix_geometric_and_linear_progressions() -> None:
    assert generate_context_steps(2048, 32768, "x2") == (2048, 4096, 8192, 16384, 32768)
    assert generate_context_steps(2048, 10000, "x2") == (2048, 4096, 8192, 10000)
    assert generate_context_steps(4096, 16384, "4096") == (4096, 8192, 12288, 16384)
    assert generate_context_steps(4096, 4096, "x2") == (4096,)

    rows = evaluate_matrix(
        load_preset("llama-3-8b"),
        min_context=2048,
        max_context=65536,
        step_spec="x2",
        weight_quant="q4_k_m",
        kv_quant="q8_0",
        vram_limit_gib=8.0,
    )
    assert len(rows) == 6
    assert rows[0].breakdown.fits is True
    assert rows[-1].breakdown.fits is False
