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
