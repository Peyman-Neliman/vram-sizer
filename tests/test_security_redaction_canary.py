"""Security, home-path redaction, and secret canary non-leak tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from vram_sizer.cli import main
from vram_sizer.models import ExitCode
from vram_sizer.redactor import REDACTED, redact_path, redact_text

CANARY = "CANARY_SECRET_DO_NOT_LEAK_99"


def test_user_home_paths_are_redacted_across_windows_and_posix() -> None:
    assert redact_path(r"C:\Users\Alice\models\config.json") == r"~\models\config.json"
    assert redact_path("C:/Users/Alice/models/config.json") == "~/models/config.json"
    assert redact_path("/home/alice/models/config.json") == "~/models/config.json"
    assert redact_path("/Users/alice/models/config.json") == "~/models/config.json"
    assert redact_path("") == ""
    assert redact_text("") == ""


def test_canary_secrets_never_leak_in_redactor_or_cli_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sample = (
        f"path=C:\\Users\\Alice\\dir HF_TOKEN={CANARY} "
        f'Authorization: Bearer {CANARY} "API_KEY": "{CANARY}" '
        "hf_CANARY0000000000000000"
    )
    scrubbed = redact_text(sample)
    assert "Alice" not in scrubbed
    assert CANARY not in scrubbed
    assert "hf_CANARY" not in scrubbed
    assert REDACTED in scrubbed

    # Missing Windows-style user path in CLI error must be redacted to '~'
    assert main(["eval", "-m", r"C:\Users\AlicePrivate\missing_model.json"]) == int(ExitCode.ERROR)
    cap = capsys.readouterr()
    assert "AlicePrivate" not in cap.err
    assert "AlicePrivate" not in cap.out
    assert "~" in cap.err

    # Broken JSON containing a canary secret must never leak the secret on stderr/stdout
    leaky = tmp_path / "leaky.json"
    leaky.write_text(f'{{"API_TOKEN": "{CANARY}", "num_layers":', encoding="utf-8")
    assert main(["eval", "-m", str(leaky)]) == int(ExitCode.ERROR)
    cap2 = capsys.readouterr()
    assert CANARY not in cap2.err
    assert CANARY not in cap2.out


def test_cli_performs_zero_filesystem_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["eval", "-m", "llama-3-8b", "-c", "4096"]) == int(ExitCode.CLEAN)
    assert main(["matrix", "-m", "llama-3-8b", "--vram-limit", "12"]) == int(ExitCode.CLEAN)
    assert list(tmp_path.iterdir()) == []
