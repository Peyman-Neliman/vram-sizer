"""Regression tests for v0.1.1 presets, JSON schema stability, and CLI validation edge cases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vram_sizer import __version__
from vram_sizer.cli import main
from vram_sizer.estimator import calculate_vram, list_presets, load_preset
from vram_sizer.models import ExitCode

FIXTURES = Path(__file__).parent / "fixtures"

EXPECTED_BREAKDOWN_BASE_KEYS = {
    "model",
    "display_name",
    "params_billions",
    "weight_quant",
    "kv_quant",
    "context_length",
    "batch_size",
    "kv_bytes_per_token",
    "bytes",
    "mib",
    "gib",
}
EXPECTED_UNIT_KEYS = {"weights", "kv_cache", "cuda_overhead", "total"}
EXPECTED_LIMIT_KEYS = {"vram_limit_gib", "fits", "headroom_gib", "max_safe_context"}


def test_v011_presets_exact_architecture_and_math() -> None:
    presets = {p.name: p for p in list_presets()}
    assert len(presets) >= 13
    assert {"llama-3.2-3b", "qwen-3-32b", "deepseek-r1-distill-14b"}.issubset(presets)

    # Meta Llama 3.2 3B: 28L, 8 kv_heads, 128 head_dim -> fp16 KV = 2*28*8*128*2 = 114,688 B/tok
    llama32 = load_preset("llama-3.2-3b")
    res_l32 = calculate_vram(
        llama32,
        context_length=8192,
        weight_quant="q4_k_m",
        kv_quant="fp16",
        vram_limit_gib=8.0,
    )
    assert res_l32.kv_bytes_per_token == 114_688
    assert res_l32.fits is True

    # Qwen 3 32B: 64L, 8 kv_heads, 128 head_dim, 40,960 native ctx -> q8_0 KV = 139,264 B/tok
    qwen3 = load_preset("qwen-3-32b")
    assert qwen3.max_context == 40_960
    res_q3 = calculate_vram(
        qwen3,
        context_length=32_768,
        weight_quant="q4_k_m",
        kv_quant="q8_0",
        vram_limit_gib=24.0,
    )
    assert res_q3.kv_bytes_per_token == 139_264
    assert res_q3.fits is True

    # DeepSeek-R1-Distill-Qwen-14B: 48L, 8 kv_heads, 128 head_dim -> q8_0 KV = 104,448 B/tok
    ds14 = load_preset("deepseek-r1-distill-14b")
    res_ds14 = calculate_vram(
        ds14,
        context_length=32_768,
        weight_quant="q4_k_m",
        kv_quant="q8_0",
        vram_limit_gib=12.0,
    )
    assert res_ds14.kv_bytes_per_token == 104_448
    # Real Q4_K_M 14B GGUF is ~9 GB: 32k ctx no longer "fits" a 12 GiB card.
    assert res_ds14.fits is False
    assert res_ds14.max_safe_context is not None
    assert 25_000 < res_ds14.max_safe_context < 28_000


def test_eval_json_schema_stability(capsys: pytest.CaptureFixture[str]) -> None:
    # Without --vram-limit
    assert main(
        ["eval", "-m", "llama-3.2-3b", "-c", "8192", "-w", "q4_k_m", "-k", "q8_0", "--json"]
    ) == int(ExitCode.CLEAN)
    no_limit = json.loads(capsys.readouterr().out)
    assert set(no_limit.keys()) == {
        "schema_version",
        "tool",
        "tool_version",
        "command",
        "result",
    }
    assert no_limit["schema_version"] == "1.0"
    assert no_limit["tool"] == "vram-sizer"
    assert no_limit["tool_version"] == __version__
    assert no_limit["command"] == "eval"

    res = no_limit["result"]
    assert set(res.keys()) == EXPECTED_BREAKDOWN_BASE_KEYS
    for unit_key in ("bytes", "mib", "gib"):
        assert set(res[unit_key].keys()) == EXPECTED_UNIT_KEYS

    # With --vram-limit
    assert main(
        [
            "eval",
            "-m",
            "qwen-3-32b",
            "-c",
            "32768",
            "-w",
            "q4_k_m",
            "-k",
            "q8_0",
            "--vram-limit",
            "24",
            "--json",
        ]
    ) == int(ExitCode.CLEAN)
    with_limit = json.loads(capsys.readouterr().out)
    res_lim = with_limit["result"]
    assert set(res_lim.keys()) == EXPECTED_BREAKDOWN_BASE_KEYS | EXPECTED_LIMIT_KEYS
    assert isinstance(res_lim["fits"], bool)
    assert isinstance(res_lim["headroom_gib"], float)
    assert isinstance(res_lim["max_safe_context"], int)


def test_matrix_and_presets_json_schema_stability(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(
        [
            "matrix",
            "-m",
            "deepseek-r1-distill-14b",
            "--min-context",
            "4096",
            "--max-context",
            "32768",
            "--step",
            "x2",
            "-w",
            "q4_k_m",
            "-k",
            "q8_0",
            "--vram-limit",
            "16",
            "--json",
        ]
    ) == int(ExitCode.CLEAN)
    matrix = json.loads(capsys.readouterr().out)
    assert set(matrix.keys()) == {
        "schema_version",
        "tool",
        "tool_version",
        "command",
        "model",
        "display_name",
        "weight_quant",
        "kv_quant",
        "batch_size",
        "vram_limit_gib",
        "max_safe_context",
        "rows",
    }
    assert matrix["schema_version"] == "1.0"
    assert matrix["tool_version"] == __version__
    assert matrix["command"] == "matrix"
    assert len(matrix["rows"]) == 4
    for row in matrix["rows"]:
        assert set(row.keys()) == EXPECTED_BREAKDOWN_BASE_KEYS | EXPECTED_LIMIT_KEYS

    assert main(["presets", "--json"]) == int(ExitCode.CLEAN)
    preset_rows = json.loads(capsys.readouterr().out)
    assert isinstance(preset_rows, list)
    assert len(preset_rows) >= 13
    expected_preset_keys = {
        "name",
        "display_name",
        "params_billions",
        "num_layers",
        "num_attention_heads",
        "num_kv_heads",
        "head_dim",
        "max_context",
    }
    for item in preset_rows:
        assert set(item.keys()) == expected_preset_keys


@pytest.mark.parametrize(
    ("argv", "expected_err"),
    [
        (["eval", "-m", "llama-3-8b", "-k", "int2"], "Invalid KV-cache quantization"),
        (["eval", "-m", "llama-3-8b", "-c", "-512"], "positive integer"),
        (["eval", "-m", "llama-3-8b", "-b", "0"], "positive integer"),
        (["eval", "-m", "llama-3-8b", "--vram-limit", "0"], "finite positive"),
        (["eval", "-m", "llama-3-8b", "--vram-limit", "-16"], "finite positive"),
        (["eval", "-m", "llama-3-8b", "--cuda-overhead", "-100"], "non-negative"),
        (
            ["matrix", "-m", "llama-3-8b", "--min-context", "16384", "--max-context", "4096"],
            "cannot exceed",
        ),
        (
            ["matrix", "-m", "llama-3-8b", "--step", "x0.5"],
            "multiplier",
        ),
        (
            ["matrix", "-m", "llama-3-8b", "--step", "-2048"],
            "positive integer",
        ),
        (
            ["matrix", "-m", "llama-3-8b", "--step", "bogus"],
            "Invalid linear step",
        ),
        (
            ["matrix", "-m", "llama-3-8b", "-k", "fp4"],
            "Invalid KV-cache quantization",
        ),
        (
            ["eval", "-m", str(FIXTURES / "custom_hf_config.json")],
            "params_billions",
        ),
    ],
)
def test_cli_edge_case_validation_errors(
    argv: list[str],
    expected_err: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(argv) == int(ExitCode.ERROR)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert expected_err in captured.err


def test_cli_malformed_json_file_exits_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken = tmp_path / "broken_model.json"
    broken.write_text('{"params_billions": 7.0,}', encoding="utf-8")
    assert main(["eval", "-m", str(broken)]) == int(ExitCode.ERROR)
    assert "Malformed JSON" in capsys.readouterr().err
