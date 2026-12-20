"""End-to-end CLI tests covering subcommands, JSON output, and exit codes."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from vram_sizer import __version__
from vram_sizer.cli import main
from vram_sizer.models import ExitCode

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"


def test_version_single_sourced_with_pyproject() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    assert m is not None
    assert m.group(1) == __version__


def test_cli_version_presets_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["version"]) == int(ExitCode.CLEAN)
    assert __version__ in capsys.readouterr().out

    assert main(["--version"]) == int(ExitCode.CLEAN)
    assert __version__ in capsys.readouterr().out

    assert main([]) == int(ExitCode.CLEAN)
    assert "vram-sizer" in capsys.readouterr().out

    assert main(["presets"]) == int(ExitCode.CLEAN)
    table = capsys.readouterr().out
    assert "llama-3-8b" in table
    assert "qwen-2.5-32b" in table

    assert main(["presets", "--json"]) == int(ExitCode.CLEAN)
    data = json.loads(capsys.readouterr().out)
    assert len(data) >= 10


def test_cli_eval_table_json_and_vram_limit_exit_codes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Clean fit -> exit 0
    assert main(
        [
            "eval",
            "-m",
            "llama-3-8b",
            "-c",
            "8192",
            "-w",
            "q4_k_m",
            "-k",
            "q8_0",
            "--vram-limit",
            "12",
            "--verbose",
        ]
    ) == int(ExitCode.CLEAN)
    cap = capsys.readouterr()
    assert "FITS" in cap.out
    assert "llama-3-8b" in cap.out
    assert "[debug]" in cap.err

    # Over VRAM limit -> exit 1 + global --json placement
    assert main(
        [
            "--json",
            "eval",
            "--model",
            "qwen-2.5-32b",
            "--context",
            "32768",
            "--weight-quant",
            "q4_k_m",
            "--kv-quant",
            "fp16",
            "--vram-limit",
            "24",
        ]
    ) == int(ExitCode.OVER_LIMIT)
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == "1.0"
    assert payload["command"] == "eval"
    assert payload["result"]["fits"] is False
    assert payload["result"]["max_safe_context"] > 20000


def test_cli_matrix_table_json_and_all_oom_exit_code(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Partial fit -> exit 0
    assert main(
        [
            "matrix",
            "--model",
            "qwen-2.5-32b",
            "--min-context",
            "2048",
            "--max-context",
            "65536",
            "--step",
            "x2",
            "--weight-quant",
            "q4_k_m",
            "--kv-quant",
            "fp16",
            "--vram-limit",
            "24",
        ]
    ) == int(ExitCode.CLEAN)
    out = capsys.readouterr().out
    assert "FITS" in out
    assert "OOM" in out
    assert "Max safe context" in out

    # No limit JSON matrix -> exit 0
    assert main(
        [
            "matrix",
            "-m",
            str(FIXTURES / "custom_native_model.json"),
            "--min-context",
            "4096",
            "--max-context",
            "16384",
            "--step",
            "4096",
            "--json",
        ]
    ) == int(ExitCode.CLEAN)
    jdata = json.loads(capsys.readouterr().out)
    assert jdata["command"] == "matrix"
    assert len(jdata["rows"]) == 4

    # All rows OOM -> exit 1
    assert main(
        [
            "matrix",
            "-m",
            "llama-3.3-70b",
            "--min-context",
            "2048",
            "--max-context",
            "8192",
            "--weight-quant",
            "fp16",
            "--vram-limit",
            "24",
            "--verbose",
        ]
    ) == int(ExitCode.OVER_LIMIT)
    cap = capsys.readouterr()
    assert "none in range" in cap.out
    assert "[debug]" in cap.err


def test_cli_validation_errors_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["eval", "-m", "nonexistent-model"]) == int(ExitCode.ERROR)
    assert "Unknown model preset" in capsys.readouterr().err

    assert main(["eval", "-m", "llama-3-8b", "-c", "0"]) == int(ExitCode.ERROR)
    assert "positive integer" in capsys.readouterr().err

    assert main(["eval", "-m", "llama-3-8b", "-w", "int1"]) == int(ExitCode.ERROR)
    assert "Invalid weight quantization" in capsys.readouterr().err
