"""Regression tests for v0.1.2 crash, DoS and leak paths found in the v0.2.0 review."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from vram_sizer.cli import main
from vram_sizer.estimator import MAX_CONFIG_BYTES, load_architecture
from vram_sizer.models import ExitCode, ValidationError
from vram_sizer.redactor import redact_path, redact_text, sanitize_label

CANARY = "CANARY_SECRET_DO_NOT_LEAK_99"
USER = "BobSecretUser"
DENSE = {
    "params_billions": 7.0,
    "num_layers": 32,
    "num_attention_heads": 32,
    "num_kv_heads": 8,
    "head_dim": 128,
}


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    rc = main(argv)
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def _assert_clean_error(rc: int, out: str, err: str) -> None:
    assert rc == int(ExitCode.ERROR)
    assert out == ""
    assert "\nERROR: " in "\n" + err  # a trained-max WARNING line may precede it
    assert "Traceback" not in err


def test_nested_text_config_loads_and_top_level_keys_win(tmp_path: Path) -> None:
    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps(
            {
                "model_type": "gemma3",
                "params_billions": 12.2,
                "text_config": {
                    "model_type": "gemma3_text",
                    "num_hidden_layers": 48,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 8,
                    "head_dim": 256,
                    "max_position_embeddings": 131072,
                },
                "vision_config": {"num_hidden_layers": 27},
            }
        ),
        encoding="utf-8",
    )
    arch = load_architecture(str(cfg))
    assert (arch.num_layers, arch.num_kv_heads, arch.head_dim) == (48, 8, 256)
    assert arch.params_billions == 12.2
    assert arch.display_name == "gemma3"
    assert arch.max_context == 131072


def test_deeply_nested_json_exits_2_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    deep = tmp_path / "deep.json"
    deep.write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")
    rc, out, err = _run(["eval", "-m", str(deep)], capsys)
    _assert_clean_error(rc, out, err)
    assert "nested too deeply" in err
    assert "[VS-E107]" in err


def test_gguf_file_is_named_and_never_read_beyond_its_magic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gguf = tmp_path / "model.gguf"
    with gguf.open("wb") as fh:
        fh.write(b"GGUF\x03\x00\x00\x00")
        fh.truncate(64 * 1024 * 1024)  # sparse 64 MiB file

    read_sizes: list[int] = []
    real_open = Path.open

    def spy_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        handle = real_open(self, *args, **kwargs)
        if self.name != "model.gguf":
            return handle
        real_read = handle.read

        def read(size: int = -1) -> bytes:
            data: bytes = real_read(size)
            read_sizes.append(len(data))
            return data

        handle.read = read
        return handle

    monkeypatch.setattr(Path, "open", spy_open)
    rc, out, err = _run(["eval", "-m", str(gguf)], capsys)
    _assert_clean_error(rc, out, err)
    assert "GGUF model file" in err
    # v0.3.0 parses the 24-byte GGUF header (magic, version, tensor_count, kv_count)
    # and never reads the 64 MiB tensor payload.
    assert sum(read_sizes) <= 24


def test_oversized_json_is_rejected_before_reading_the_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    big = tmp_path / "big.json"
    with big.open("wb") as fh:
        fh.write(b"{")
        fh.truncate(MAX_CONFIG_BYTES * 8)

    real_open = Path.open
    total = {"read": 0}

    def spy_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        handle = real_open(self, *args, **kwargs)
        if self.name != "big.json":
            return handle
        real_read = handle.read

        def read(size: int = -1) -> bytes:
            data: bytes = real_read(size)
            total["read"] += len(data)
            return data

        handle.read = read
        return handle

    monkeypatch.setattr(Path, "open", spy_open)
    rc, out, err = _run(["eval", "-m", str(big)], capsys)
    _assert_clean_error(rc, out, err)
    assert "byte limit" in err
    assert total["read"] <= 4


def test_unreadable_file_exits_2_and_never_echoes_the_repr_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "locked.json"
    cfg.write_text(json.dumps(DENSE), encoding="utf-8")
    real_open = Path.open

    def deny(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name != "locked.json":
            return real_open(self, *args, **kwargs)
        raise PermissionError(13, "Permission denied", rf"C:\Users\{USER}\models\locked.json")

    monkeypatch.setattr(Path, "open", deny)
    rc, out, err = _run(["eval", "-m", str(cfg)], capsys)
    _assert_clean_error(rc, out, err)
    assert "Permission denied" in err
    assert "[VS-E108]" in err
    assert USER not in err


def test_utf16_config_gets_a_powershell_hint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "ps51.json"
    cfg.write_bytes(json.dumps(DENSE).encode("utf-16"))  # BOM + UTF-16LE, like PS 5.1 '>'
    rc, out, err = _run(["eval", "-m", str(cfg)], capsys)
    _assert_clean_error(rc, out, err)
    assert "Invalid UTF-8" in err
    assert "UTF-16" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["eval", "-m", "llama-3-8b", "--vram-limit", "1e300"],
        ["eval", "-m", "llama-3-8b", "--cuda-overhead", "1e303"],
        ["eval", "-m", "llama-3-8b", "--params", "1e300"],
        ["eval", "-m", "llama-3-8b", "-c", "1" + "0" * 400],
        ["eval", "-m", "llama-3-8b", "-b", "1" + "0" * 400],
        ["matrix", "-m", "llama-3-8b", "--max-context", "1" + "0" * 400],
    ],
)
def test_finite_but_huge_inputs_exit_2_instead_of_overflowing(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    rc, out, err = _run(argv, capsys)
    _assert_clean_error(rc, out, err)


@pytest.mark.parametrize(
    "payload",
    [
        {**DENSE, "params_billions": 1e300},
        {**DENSE, "num_layers": 10**400},
        {**DENSE, "head_dim": 10**12},
    ],
)
def test_huge_values_in_custom_json_exit_2(
    payload: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "huge.json"
    cfg.write_text(json.dumps(payload), encoding="utf-8")
    rc, out, err = _run(["eval", "-m", str(cfg)], capsys)
    _assert_clean_error(rc, out, err)
    assert "[VS-E105]" in err or "finite positive" in err


def test_huge_geometric_step_no_longer_overflows(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out, _err = _run(["matrix", "-m", "llama-3-8b", "--step", "x1e308", "--json"], capsys)
    assert rc == int(ExitCode.CLEAN)
    rows = json.loads(out)["rows"]
    assert [r["context_length"] for r in rows] == [2048, 131072]


def test_unexpected_exception_is_redacted_and_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"boom at C:\\Users\\{USER}\\x HF_TOKEN={CANARY}")

    monkeypatch.setattr("vram_sizer.cli.calculate_vram", boom)
    for argv in (["eval", "-m", "llama-3-8b"], ["eval", "-m", "llama-3-8b", "--verbose"]):
        rc, _out, err = _run(argv, capsys)
        assert rc == int(ExitCode.ERROR)
        assert "[VS-E109]" in err
        assert USER not in err
        assert CANARY not in err


@pytest.mark.parametrize(
    "path_text",
    [
        rf"C:\Users\{USER}\models\config.json",
        rf"C:\\Users\\{USER}\\models\\config.json",
        rf"'C:\\\\Users\\\\{USER}\\\\config.json'",
        rf"\\wsl$\Ubuntu\home\{USER}\config.json",
        rf"\\wsl.localhost\Ubuntu-24.04\home\{USER}\config.json",
        rf"\\PC01\C$\Users\{USER}\config.json",
        rf"\\?\C:\Users\{USER}\config.json",
        f"/mnt/c/Users/{USER}/Downloads/config.json",
        f"/home/{USER}/models/config.json",
        f"C:/Users/{USER}/models/config.json",
        rf"C:\Users\Jane {USER}\models\config.json",
    ],
)
def test_home_paths_are_redacted_in_unc_wsl_and_escaped_forms(path_text: str) -> None:
    assert USER not in redact_path(path_text)
    assert USER not in redact_text(f"[Errno 13] Permission denied: {path_text!r}")


def test_existing_redaction_shapes_are_unchanged() -> None:
    assert redact_path(r"C:\Users\Alice\models\config.json") == r"~\models\config.json"
    assert redact_path("/home/alice/models/config.json") == "~/models/config.json"
    assert redact_path("/mnt/c/Users/alice/x.json") == "~/x.json"
    assert redact_text(r"C:\Users\bob is missing") == "~ is missing"


def test_untrusted_names_are_stripped_of_terminal_controls_and_secrets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # NTFS forbids ASCII control chars (<0x20) in filenames; test ESC in filename on POSIX
    # and always test ESC + bidi controls in display_name and sanitize_label directly.
    fname = "evil\u202e[2Jname.json" if os.name == "nt" else "evil\u202e\u001b[2Jname.json"
    cfg = tmp_path / fname
    cfg.write_text(
        json.dumps(
            {
                **DENSE,
                "display_name": "\u001b[31mPWNED hf_ABCDEFGHIJKLMNOPQRSTUV\u001b[0m",
                "API_TOKEN": CANARY,
            }
        ),
        encoding="utf-8",
    )
    for extra in ([], ["--json"], ["--verbose"]):
        rc, out, err = _run(["eval", "-m", str(cfg), *extra], capsys)
        assert rc == int(ExitCode.CLEAN)
        for stream in (out, err):
            assert "\u001b" not in stream
            assert "\\u001b" not in stream
            assert "\u202e" not in stream
            assert "hf_ABCDEFGHIJKLMNOPQRSTUV" not in stream
            assert CANARY not in stream
    sanitized_name = sanitize_label("evil\u202e\u001b[2Jname")
    assert "\u001b" not in sanitized_name
    assert "\u202e" not in sanitized_name
    assert sanitize_label("a" * 500).endswith("...")
    assert len(sanitize_label("a" * 500)) == 200


def test_sanitize_redacts_before_truncating() -> None:
    secret = "hf_" + "A" * 300
    assert "AAAA" not in sanitize_label(secret, max_chars=40)


def test_bounded_reader_handles_files_that_misreport_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # procfs/sysfs files report st_size == 0; the read itself must stay bounded.
    cfg = tmp_path / "proc_like.json"
    cfg.write_bytes(b" " * (MAX_CONFIG_BYTES + 10))
    monkeypatch.setattr("vram_sizer.estimator.os.fstat", lambda _fd: _ZeroStat())
    with pytest.raises(ValidationError, match="byte limit"):
        load_architecture(str(cfg))


class _ZeroStat:
    st_size = 0
