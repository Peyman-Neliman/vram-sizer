"""Edge-case validation tests for invalid inputs and malformed JSON configs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from vram_sizer.estimator import (
    calculate_vram,
    generate_context_steps,
    load_architecture,
    load_preset,
)
from vram_sizer.models import ValidationError


def test_invalid_numeric_and_quant_inputs_raise_validation_error() -> None:
    arch = load_preset("llama-3-8b")

    with pytest.raises(ValidationError):
        calculate_vram(arch, context_length=0)
    with pytest.raises(ValidationError):
        calculate_vram(arch, context_length=-1024)
    with pytest.raises(ValidationError):
        calculate_vram(arch, batch_size=0)
    with pytest.raises(ValidationError):
        calculate_vram(arch, cuda_overhead_mib=-1.0)
    with pytest.raises(ValidationError):
        calculate_vram(arch, cuda_overhead_mib=math.inf)
    with pytest.raises(ValidationError):
        calculate_vram(arch, weight_quant="bogus")
    with pytest.raises(ValidationError):
        calculate_vram(arch, kv_quant="bogus")
    with pytest.raises(ValidationError):
        calculate_vram(arch, vram_limit_gib=0.0)
    with pytest.raises(ValidationError):
        calculate_vram(arch, vram_limit_gib=-8.0)


def test_invalid_matrix_steps_raise_validation_error() -> None:
    with pytest.raises(ValidationError):
        generate_context_steps(0, 4096, "x2")
    with pytest.raises(ValidationError):
        generate_context_steps(8192, 4096, "x2")
    with pytest.raises(ValidationError):
        generate_context_steps(2048, 4096, "")
    with pytest.raises(ValidationError):
        generate_context_steps(2048, 4096, "x1.0")
    with pytest.raises(ValidationError):
        generate_context_steps(2048, 4096, "xabc")
    with pytest.raises(ValidationError):
        generate_context_steps(2048, 4096, "0")
    with pytest.raises(ValidationError):
        generate_context_steps(2048, 4096, "notanint")


def test_malformed_and_edge_case_custom_json_files(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_architecture("")

    with pytest.raises(ValidationError):
        load_preset("no-such-preset")

    # Missing JSON file
    with pytest.raises(ValidationError):
        load_architecture(str(tmp_path / "missing.json"))

    # Invalid UTF-8 bytes
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfeinvalid")
    with pytest.raises(ValidationError, match="Invalid UTF-8"):
        load_architecture(str(bad_utf8))

    # Malformed JSON syntax
    bad_json = tmp_path / "broken.json"
    bad_json.write_text('{"num_layers": 32,}', encoding="utf-8")
    with pytest.raises(ValidationError, match="Malformed JSON"):
        load_architecture(str(bad_json))

    # Non-object JSON
    arr_json = tmp_path / "arr.json"
    arr_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValidationError, match="must be a JSON object"):
        load_architecture(str(arr_json))

    # Missing params_billions
    no_params = tmp_path / "no_params.json"
    no_params.write_text(
        json.dumps({"num_layers": 32, "num_attention_heads": 32, "head_dim": 128}),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="params_billions"):
        load_architecture(str(no_params))

    # num_kv_heads > num_attention_heads
    bad_kv = tmp_path / "bad_kv.json"
    bad_kv.write_text(
        json.dumps(
            {
                "params_billions": 7.0,
                "num_layers": 32,
                "num_attention_heads": 16,
                "num_kv_heads": 32,
                "head_dim": 128,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="cannot exceed"):
        load_architecture(str(bad_kv))

    # Non-divisible hidden_size
    bad_hidden = tmp_path / "bad_hidden.json"
    bad_hidden.write_text(
        json.dumps(
            {
                "params_billions": 7.0,
                "num_layers": 32,
                "num_attention_heads": 32,
                "hidden_size": 4097,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="divisible"):
        load_architecture(str(bad_hidden))

    # UTF-8 BOM valid JSON loads transparently on Windows
    bom_ok = tmp_path / "bom_model.json"
    bom_ok.write_bytes(
        b"\xef\xbb\xbf"
        + json.dumps(
            {
                "params_billions": 3.0,
                "num_layers": 24,
                "num_attention_heads": 24,
                "num_kv_heads": 8,
                "head_dim": 128,
            }
        ).encode("utf-8")
    )
    loaded = load_architecture(str(bom_ok))
    assert loaded.params_billions == 3.0


def test_context_above_trained_max_warns_on_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    from vram_sizer.cli import main

    assert main(["eval", "-m", "gemma-2-9b", "-c", "32768", "-w", "q4_k_m"]) == 0
    assert "exceeds gemma-2-9b's trained maximum of 8,192" in capsys.readouterr().err


def test_gguf_rates_never_undercut_block_floors_or_reference_files() -> None:
    from vram_sizer.estimator import KV_BYTES_PER_ELEMENT, WEIGHT_BYTES_PER_PARAM

    floors = {
        "q8_0": 34 / 32,
        "q6_k": 210 / 256,
        "q5_k_m": 176 / 256,
        "q4_k_m": 144 / 256,
        "q4_0": 18 / 32,
        "q2_k": 84 / 256,
    }
    for quant, floor in floors.items():
        assert WEIGHT_BYTES_PER_PARAM[quant] >= floor, quant

    # Published GGUF sizes in bytes (bartowski): estimate must be within [-0.5%, +7%].
    reference = {
        ("q4_k_m", 8.03): 4_920_739_168,
        ("q8_0", 8.03): 8.54e9,
        ("q6_k", 8.03): 6.60e9,
        ("q5_k_m", 8.03): 5.73e9,
        ("q4_0", 8.03): 4.68e9,
        ("q2_k", 8.03): 3.18e9,
        ("q4_k_m", 32.76): 19.85e9,
        ("q5_k_m", 32.76): 23.26e9,
        ("q6_k", 32.76): 26.89e9,
        ("q4_0", 32.76): 18.71e9,
        ("q2_k", 32.76): 12.3e9,
    }
    for (quant, params_b), real_bytes in reference.items():
        ratio = params_b * 1e9 * WEIGHT_BYTES_PER_PARAM[quant] / real_bytes
        assert 0.995 <= ratio <= 1.07, (quant, params_b, ratio)

    # KV-cache blocks are uniform, so their rates are exact.
    assert KV_BYTES_PER_ELEMENT["q8_0"] == 34 / 32
    assert KV_BYTES_PER_ELEMENT["q4_0"] == 18 / 32
