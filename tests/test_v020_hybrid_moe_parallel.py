"""v0.2.0: hybrid attention, MoE presets, --parallel-slots and the v0.1.x compatibility contract."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pytest

from vram_sizer import __version__
from vram_sizer.cli import main
from vram_sizer.estimator import (
    WEIGHT_BYTES_PER_PARAM,
    calculate_vram,
    load_architecture,
    load_preset,
)
from vram_sizer.models import MIB, ExitCode, ValidationError

FIXTURES = Path(__file__).parent / "fixtures"
QWEN4_HF = FIXTURES / "qwen4_35b_a3b_config.json"
QWEN4 = "qwen-4-35b-a3b"
CANARY = "CANARY_SECRET_DO_NOT_LEAK_99"

# Gated DeltaNet state per sequence: 30 layers x (32*128*128 + 3*(2*16*128 + 32*128)) x 4 B
QWEN4_STATE_PER_SEQ = 30 * (32 * 128 * 128 + 3 * (2 * 16 * 128 + 32 * 128)) * 4
QWEN4_EXPERT_PARAMS_B = 40 * 256 * 3 * 2048 * 512 / 1e9
# n-gram table: ceil(ngram_vocab_size_base / 512) * 512 rows x ple_embed_dim (== hidden_size)
QWEN4_NGRAM_PARAMS_B = 10_000_384 * 2048 / 1e9


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    rc = main(argv)
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def _hf_variant(tmp_path: Path, **text_overrides: Any) -> Path:
    data = json.loads(QWEN4_HF.read_text(encoding="utf-8"))
    for key, value in text_overrides.items():
        if value is None:
            data["text_config"].pop(key, None)
        else:
            data["text_config"][key] = value
    out = tmp_path / "config.json"
    out.write_text(json.dumps(data), encoding="utf-8")
    return out


# --- preset & parser ---------------------------------------------------------------------


def test_qwen4_preset_matches_verified_config_values() -> None:
    arch = load_preset(QWEN4)
    assert (arch.num_layers, arch.num_attention_heads, arch.num_kv_heads, arch.head_dim) == (
        40,
        16,
        2,
        256,
    )
    assert arch.max_context == 1_048_576
    assert arch.hybrid is not None
    assert (arch.hybrid.kv_layers, arch.hybrid.recurrent_layers) == (10, 30)
    assert arch.hybrid.recurrent_state_bytes_per_seq == QWEN4_STATE_PER_SEQ == 65_863_680
    assert (arch.hybrid.indexer_kv_heads, arch.hybrid.indexer_head_dim) == (1, 128)
    assert arch.moe is not None
    assert (arch.moe.num_experts, arch.moe.experts_per_token, arch.moe.shared_experts) == (
        256,
        8,
        1,
    )
    assert arch.moe.expert_params_billions == pytest.approx(QWEN4_EXPERT_PARAMS_B)
    assert arch.moe.active_params_billions == 3.0
    assert arch.host_params_billions == QWEN4_NGRAM_PARAMS_B
    assert arch.revision is not None and arch.revision.startswith("Qwen/Qwen4-35B-A3B@")
    assert arch.notes == ()


def test_hf_config_and_preset_agree(tmp_path: Path) -> None:
    preset = load_preset(QWEN4)
    hf = load_architecture(str(QWEN4_HF), params_override=35.04)
    assert hf.display_name == "qwen4_moe"
    assert hf.kv_layers == preset.kv_layers == 10
    assert (hf.num_kv_heads, hf.head_dim, hf.max_context) == (2, 256, 1_048_576)
    assert hf.hybrid == preset.hybrid
    assert hf.moe is not None and preset.moe is not None
    assert hf.moe.expert_params_billions == pytest.approx(preset.moe.expert_params_billions)
    assert (hf.moe.num_experts, hf.moe.experts_per_token, hf.moe.shared_experts) == (256, 8, 1)
    assert hf.host_params_billions == preset.host_params_billions == QWEN4_NGRAM_PARAMS_B
    assert hf.notes == ()
    # full_attention_interval alone gives the same layout
    only_interval = _hf_variant(tmp_path, layer_types=None)
    assert load_architecture(str(only_interval), params_override=35.04).hybrid == preset.hybrid


def test_official_key_set_sizes_exactly_like_the_preset(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The fixture carries every key of the official config.json (hyper-connection, PLE and
    # rope keys, the nested mtp block). Only the names and the card-only fields may differ.
    flags = ["-w", "q4_k_m", "-k", "q8_0", "-c", "131072", "--parallel-slots", "4"]
    flags += ["--context-scope", "total", "--json"]
    rc_hf, out_hf, err_hf = _run(["eval", "-m", str(QWEN4_HF), "--params", "35.04", *flags], capsys)
    rc_pre, out_pre, err_pre = _run(["eval", "-m", QWEN4, *flags], capsys)
    assert (rc_hf, rc_pre, err_hf, err_pre) == (0, 0, "", "")
    results = [json.loads(out)["result"] for out in (out_hf, out_pre)]
    for result in results:
        del result["model"], result["display_name"]
        architecture = result["extensions"]["architecture"]
        architecture.pop("revision", None)  # preset only
        architecture["moe"].pop("active_params_billions", None)  # model card, not config.json
    assert results[0] == results[1]


def test_nested_mtp_block_is_not_counted_as_model_layers(tmp_path: Path) -> None:
    # config.json nests the MTP head as its own stack (layer_types ["full_attention"]); it
    # must not leak into the layer counts. llama.cpp's measured VRAM excludes it too.
    data = json.loads(QWEN4_HF.read_text(encoding="utf-8"))
    assert data["text_config"]["mtp"]["layer_types"] == ["full_attention"]
    data["text_config"]["mtp"].update(layer_types=["full_attention"] * 3, num_hidden_layers=3)
    data["text_config"]["mtp_num_hidden_layers"] = 3
    variant = tmp_path / "config.json"
    variant.write_text(json.dumps(data), encoding="utf-8")
    base = load_architecture(str(QWEN4_HF), params_override=35.04)
    changed = load_architecture(str(variant), params_override=35.04)
    assert (base.num_layers, base.kv_layers) == (changed.num_layers, changed.kv_layers) == (40, 10)
    assert (base.hybrid, base.moe) == (changed.hybrid, changed.moe)
    assert changed.notes == ()


def test_directory_with_config_json_is_accepted(tmp_path: Path) -> None:
    folder = tmp_path / "Qwen4-35B-A3B"
    folder.mkdir()
    (folder / "config.json").write_text(QWEN4_HF.read_text(encoding="utf-8"), encoding="utf-8")
    arch = load_architecture(str(folder), params_override=35.04)
    assert arch.name == "Qwen4-35B-A3B"
    assert arch.kv_layers == 10


# --- calibration against published measurements ------------------------------------------


def test_attention_kv_matches_llama_cpp_at_262k() -> None:
    # llama.cpp reports 5,120 MiB (f16) and 2,720 MiB (q8_0) of KV for Qwen4-35B-A3B at 262K,
    # because only 10 of the 40 layers are attention layers.
    arch = load_preset(QWEN4)
    for kv, mib in (("fp16", 5_120), ("q8_0", 2_720)):
        b = calculate_vram(arch, context_length=262_144, kv_quant=kv)
        assert b.attention_kv_bytes - 262_144 * b.indexer_kv_bytes_per_token == mib * MIB


def test_recurrent_state_matches_llama_cpp_rs_buffer_for_four_slots() -> None:
    # llama.cpp logs a fixed ~251 MiB RS buffer for the same 30-layer DeltaNet stack, 4 slots.
    b = calculate_vram(load_preset(QWEN4), parallel_slots=4, context_scope="total")
    assert b.recurrent_state_bytes / MIB == pytest.approx(251.25)


@pytest.mark.parametrize(
    ("n_cpu_moe", "measured_mib"),
    [(None, 21_905), (20, 12_747)],  # RTX 4090, llama.cpp b12973, Q4_K_M, 32K, lazy n-gram
)
def test_total_errs_high_but_close_to_measured_vram(
    n_cpu_moe: int | None, measured_mib: int
) -> None:
    b = calculate_vram(
        load_preset(QWEN4),
        context_length=32_768,
        weight_quant="q4_k_m",
        cpu_moe_layers=n_cpu_moe,
    )
    assert 1.0 <= b.total_mib / measured_mib <= 1.05


def test_dense_formula_would_overcount_hybrid_kv_four_times(tmp_path: Path) -> None:
    hybrid = load_architecture(str(QWEN4_HF), params_override=35.04)
    flat = _hf_variant(tmp_path, layer_types=None, full_attention_interval=None)
    dense = load_architecture(str(flat), params_override=35.04)
    assert dense.hybrid is None
    h = calculate_vram(hybrid, context_length=262_144)
    d = calculate_vram(dense, context_length=262_144)
    attention_only = h.attention_kv_bytes - 262_144 * h.indexer_kv_bytes_per_token
    assert d.kv_cache_bytes == 4 * attention_only


# --- parallel slots ----------------------------------------------------------------------


def test_parallel_slots_scale_kv_per_scope() -> None:
    arch = load_preset(QWEN4)
    one = calculate_vram(arch, context_length=32_768)
    per = calculate_vram(arch, context_length=32_768, parallel_slots=4)
    tot = calculate_vram(arch, context_length=32_768, parallel_slots=4, context_scope="total")
    assert per.context_scope == "per-slot"
    assert per.attention_kv_bytes == 4 * one.attention_kv_bytes
    assert tot.attention_kv_bytes == one.attention_kv_bytes
    assert per.recurrent_state_bytes == tot.recurrent_state_bytes == 4 * QWEN4_STATE_PER_SEQ
    assert (per.batch_size, tot.batch_size) == (4, 1)  # legacy invariant
    for b in (one, per, tot):
        assert b.total_bytes == b.weight_bytes + b.kv_cache_bytes + b.cuda_overhead_bytes
        assert b.attention_kv_bytes == b.context_length * b.batch_size * b.kv_bytes_per_token


def test_per_slot_equals_batch_size_math_for_dense_presets() -> None:
    arch = load_preset("llama-3-8b")
    by_batch = calculate_vram(arch, context_length=8192, batch_size=3, vram_limit_gib=24)
    by_slots = calculate_vram(arch, context_length=8192, parallel_slots=3, vram_limit_gib=24)
    assert by_slots.total_bytes == by_batch.total_bytes
    assert by_slots.max_safe_context == by_batch.max_safe_context
    assert by_slots.has_extensions and not by_batch.has_extensions


def test_max_safe_context_reserves_recurrent_state_and_follows_scope() -> None:
    arch = load_preset(QWEN4)
    kwargs: dict[str, Any] = {"weight_quant": "q4_k_m", "vram_limit_gib": 24.0}
    per = calculate_vram(arch, parallel_slots=4, **kwargs)
    tot = calculate_vram(arch, parallel_slots=4, context_scope="total", **kwargs)
    assert per.max_safe_context is not None and tot.max_safe_context is not None
    assert tot.max_safe_context // 4 == pytest.approx(per.max_safe_context, abs=1)
    limit = round(24.0 * 1024**3)
    free = limit - tot.weight_bytes - tot.cuda_overhead_bytes - 4 * QWEN4_STATE_PER_SEQ
    assert tot.max_safe_context == free // tot.kv_bytes_per_token


@pytest.mark.parametrize(
    ("argv", "code"),
    [
        (["eval", "-m", QWEN4, "-b", "2", "--parallel-slots", "2"], "VS-E101"),
        (["eval", "-m", QWEN4, "--parallel-slots", "0"], "VS-E101"),
        (["eval", "-m", QWEN4, "--parallel-slots", str(1 << 21)], "VS-E105"),
        (["eval", "-m", QWEN4, "--context-scope", "total"], "VS-E102"),
        (
            ["eval", "-m", QWEN4, "-c", "3", "--parallel-slots", "4", "--context-scope", "total"],
            "VS-E102",
        ),
        (["eval", "-m", "llama-3-8b", "--cpu-moe"], "VS-E103"),
        (["eval", "-m", QWEN4, "--n-cpu-moe", "-1"], "VS-E103"),
        (["eval", "-m", "llama-3-8b", "--ngram-table", "gpu"], "VS-E104"),
        (["matrix", "-m", "llama-3-8b", "--n-cpu-moe", "4"], "VS-E103"),
    ],
)
def test_new_flag_errors_exit_2_with_ids(
    argv: list[str], code: str, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, out, err = _run(argv, capsys)
    assert rc == int(ExitCode.ERROR)
    assert out == ""
    assert f"[{code}]" in err
    assert "Traceback" not in err


def test_argparse_rejects_conflicting_offload_flags(capsys: pytest.CaptureFixture[str]) -> None:
    rc, _out, err = _run(["eval", "-m", QWEN4, "--cpu-moe", "--n-cpu-moe", "3"], capsys)
    assert rc == int(ExitCode.ERROR)
    assert "not allowed with argument" in err


# --- MoE offload & n-gram table ----------------------------------------------------------


def test_cpu_moe_moves_routed_experts_to_host_memory(capsys: pytest.CaptureFixture[str]) -> None:
    arch = load_preset(QWEN4)
    rate = WEIGHT_BYTES_PER_PARAM["q4_k_m"]
    full = calculate_vram(arch, weight_quant="q4_k_m", cpu_moe_layers=40)
    assert full.weight_bytes == round((35.04 - QWEN4_EXPERT_PARAMS_B) * 1e9 * rate)
    assert full.offloaded_expert_bytes == round(QWEN4_EXPERT_PARAMS_B * 1e9 * rate)
    assert full.host_bytes == full.offloaded_expert_bytes + full.ngram_table_bytes

    rc, out_all, _ = _run(["eval", "-m", QWEN4, "-w", "q4_k_m", "--cpu-moe", "--json"], capsys)
    assert rc == 0
    rc, out_50, err_50 = _run(["eval", "-m", QWEN4, "-w", "q4_k_m", "--n-cpu-moe", "50"], capsys)
    assert rc == 0
    assert "[VS-W103]" in err_50
    weights_all = json.loads(out_all)["result"]["bytes"]["weights"]
    assert weights_all == full.weight_bytes
    assert f"{full.weight_bytes:,}" in out_50


def test_cpu_moe_refuses_params_below_expert_weights(tmp_path: Path) -> None:
    arch = load_architecture(str(QWEN4_HF), params_override=3.0)
    with pytest.raises(ValidationError, match="VS-E103"):
        calculate_vram(arch, cpu_moe_layers=40)


def test_ngram_table_on_gpu_is_sized_at_least_q8_0() -> None:
    arch = load_preset(QWEN4)
    host = calculate_vram(arch, weight_quant="q4_k_m")
    gpu = calculate_vram(arch, weight_quant="q4_k_m", ngram_table="gpu")
    table = round(QWEN4_NGRAM_PARAMS_B * 1e9 * WEIGHT_BYTES_PER_PARAM["q8_0"])
    assert gpu.weight_bytes - host.weight_bytes == table == gpu.ngram_table_bytes
    assert gpu.host_bytes == 0
    bf16 = calculate_vram(arch, weight_quant="bf16", ngram_table="gpu")
    assert bf16.ngram_table_bytes == round(QWEN4_NGRAM_PARAMS_B * 1e9 * 2.0)


# --- guards against the classic MoE / hybrid mistakes -------------------------------------


def test_active_parameter_count_triggers_w101(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, out, err = _run(["eval", "-m", str(QWEN4_HF), "--params", "3"], capsys)
    assert rc == 0
    assert "[VS-W101]" in err
    assert out.startswith("vram-sizer v")


def test_hf_badge_count_with_ngram_table_triggers_w104(capsys: pytest.CaptureFixture[str]) -> None:
    rc, _out, err = _run(["eval", "-m", str(QWEN4_HF), "--params", "57"], capsys)
    assert rc == 0
    assert "[VS-W104]" in err
    rc, _out, err = _run(["eval", "-m", str(QWEN4_HF), "--params", "35.04"], capsys)
    assert rc == 0
    assert "WARNING" not in err


def test_mla_config_triggers_w105(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "deepseek.json"
    cfg.write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "num_hidden_layers": 61,
                "num_attention_heads": 128,
                "num_key_value_heads": 128,
                "hidden_size": 7168,
                "kv_lora_rank": 512,
                "n_routed_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 2048,
                "first_k_dense_replace": 3,
                "n_shared_experts": 1,
            }
        ),
        encoding="utf-8",
    )
    rc, out, err = _run(["eval", "-m", str(cfg), "--params", "671", "--json"], capsys)
    assert rc == 0
    assert "[VS-W105]" in err
    assert json.loads(out)["schema_version"] == "1.0"  # MoE metadata from user files: no 1.1
    arch = load_architecture(str(cfg), params_override=671)
    assert arch.moe is not None and arch.moe.moe_layers == 58
    assert arch.moe.shared_experts == 1


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"layer_types": ["mamba", "attention"] * 20}, "mamba"),
        ({"layer_types": ["full_attention"] * 38}, "38 entries"),
        ({"linear_num_key_heads": None}, "dimensions are missing"),
    ],
)
def test_unusable_hybrid_metadata_falls_back_to_dense_with_w102(
    overrides: dict[str, Any],
    fragment: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _hf_variant(tmp_path, **overrides)
    arch = load_architecture(str(cfg), params_override=35.04)
    assert any(n.code == "VS-W102" and fragment in n.message for n in arch.notes)
    assert arch.hybrid is None
    assert arch.kv_layers == 40  # conservative: every layer sized as attention


def test_all_linear_hf_layers_fall_back_but_native_errors_stay_strict(tmp_path: Path) -> None:
    cfg = _hf_variant(tmp_path, layer_types=["linear_attention"] * 40)
    arch = load_architecture(str(cfg), params_override=35.04)
    assert arch.hybrid is None
    assert any(n.code == "VS-W102" and "VS-E110" in n.message for n in arch.notes)
    native = tmp_path / "native.json"
    native.write_text(
        json.dumps(
            {
                "params_billions": 7.0,
                "num_layers": 32,
                "num_attention_heads": 32,
                "num_kv_heads": 8,
                "head_dim": 128,
                "kv_layers": 40,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="VS-E110"):
        load_architecture(str(native))


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_experts": "eight"},
        {"num_experts_per_tok": 512},
        {"full_attention_interval": "4", "layer_types": None},
        {"linear_conv_kernel_dim": -1},
        {"indexer_head_dim": 0},
        {"ngram_vocab_size_base": "10M"},
    ],
)
def test_malformed_hf_metadata_that_v012_accepted_still_loads(
    overrides: dict[str, Any], tmp_path: Path
) -> None:
    cfg = _hf_variant(tmp_path, **overrides)
    arch = load_architecture(str(cfg), params_override=35.04)
    assert any(n.code == "VS-W102" and "ignored" in n.message for n in arch.notes)


def test_hostile_layer_type_names_are_sanitized(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    evil = f"\u001b[2J\u202eAPI_KEY={CANARY}"
    cfg = _hf_variant(tmp_path, layer_types=[evil, "full_attention"] * 20)
    for extra in ([], ["--json"], ["--verbose"]):
        rc, out, err = _run(["eval", "-m", str(cfg), "--params", "35.04", *extra], capsys)
        assert rc == 0
        for stream in (out, err):
            assert "\u001b" not in stream
            assert "\u202e" not in stream
            assert CANARY not in stream


# --- output schema -----------------------------------------------------------------------


EXPECTED_BASE = {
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
EXPECTED_LIMIT = {"vram_limit_gib", "fits", "headroom_gib", "max_safe_context"}


def test_extended_eval_json_is_schema_1_1_superset(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["eval", "-m", QWEN4, "-w", "q4_k_m", "--vram-limit", "24", "--parallel-slots", "2"]
    rc, out, _ = _run([*argv, "--json"], capsys)
    assert rc == 0
    doc = json.loads(out)
    assert doc["schema_version"] == "1.1"
    res = doc["result"]
    assert set(res) == EXPECTED_BASE | EXPECTED_LIMIT | {"extensions"}
    assert set(res["extensions"]) == {"architecture", "memory", "parallel", "warnings"}
    mem = res["extensions"]["memory"]
    assert mem["recurrent_state_bytes"] == 2 * QWEN4_STATE_PER_SEQ
    assert res["bytes"]["kv_cache"] == mem["attention_kv_bytes"] + mem["recurrent_state_bytes"]
    total = res["bytes"]["weights"] + res["bytes"]["kv_cache"] + res["bytes"]["cuda_overhead"]
    assert res["bytes"]["total"] == total


def test_extended_matrix_rows_carry_extensions(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out, _ = _run(["matrix", "-m", QWEN4, "--max-context", "16384", "--json"], capsys)
    assert rc == 0
    doc = json.loads(out)
    assert doc["schema_version"] == "1.1"
    assert all(set(r) == EXPECTED_BASE | {"extensions"} for r in doc["rows"])


def test_presets_json_rows_keep_v01_keys_unless_extended(
    capsys: pytest.CaptureFixture[str],
) -> None:
    keys = {
        "name",
        "display_name",
        "params_billions",
        "num_layers",
        "num_attention_heads",
        "num_kv_heads",
        "head_dim",
        "max_context",
    }
    rc, out, _ = _run(["presets", "--json"], capsys)
    assert rc == 0
    rows = json.loads(out)
    assert QWEN4 in {r["name"] for r in rows}
    assert all(set(r) == keys for r in rows)
    rc, out, _ = _run(["presets", "--json", "--extended"], capsys)
    rows = json.loads(out)
    assert all(set(r) == keys | {"extensions"} for r in rows)
    qwen = next(r for r in rows if r["name"] == QWEN4)
    assert qwen["extensions"]["kv_layers"] == 10
    rc, out, _ = _run(["presets", "--extended"], capsys)
    assert f"{QWEN4}: KV-cache in 10/40 layers" in out


def test_text_output_explains_hybrid_moe_and_host_memory(
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = ["eval", "-m", QWEN4, "-c", "262144", "-k", "q8_0", "--parallel-slots", "4"]
    rc, out, _ = _run([*argv, "--context-scope", "total"], capsys)
    assert rc == 0
    assert "| slots=4 (total)" in out.splitlines()[0]
    assert "KV-cache in 10 of 40 layers" in out
    assert "--kv-quant does not apply" in out
    assert "active experts change speed, not memory" in out
    assert "Not in VRAM: n-gram table 20.48B" in out
    assert "65,536 per slot" in out


# --- v0.1.x compatibility contract -------------------------------------------------------


def _normalise(text: str) -> str:
    return (
        text.replace(f"vram-sizer v{__version__}", "vram-sizer v{V}")
        .replace(f'"tool_version": "{__version__}"', '"tool_version": "{V}"')
        .replace(f", {QWEN4}", "")  # new name in "Available presets" error lists
    )


def _without_new_preset(argv: list[str], stdout: str) -> str:
    if argv[:1] != ["presets"]:
        return stdout
    if "--json" in argv:
        rows = [r for r in json.loads(stdout) if r["name"] != QWEN4]
        return json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
    return "".join(line for line in stdout.splitlines(True) if not line.startswith(QWEN4))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def test_v012_invocations_are_byte_identical() -> None:
    golden = json.loads((FIXTURES / "golden_v012.json").read_text(encoding="utf-8"))
    assert golden["generated_by"] == "vram-sizer 0.1.2"
    assert len(golden["cases"]) >= 70
    for rc_expected, out_sha, err_sha, joined in golden["cases"]:
        argv = [
            str(FIXTURES / Path(a).name) if a.startswith("tests/fixtures/") else a
            for a in joined.split(" ")
        ]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = main(argv)
        stdout = _without_new_preset(argv, _normalise(out.getvalue()))
        assert rc == rc_expected, joined
        assert _sha(stdout) == out_sha, joined
        assert _sha(_normalise(err.getvalue())) == err_sha, joined
