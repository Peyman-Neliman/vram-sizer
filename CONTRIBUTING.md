# Contributing to vram-sizer

Thank you for contributing to **vram-sizer**!

## Development Setup

Requires Python `>=3.10`. Use an isolated virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Running Local Verification

```powershell
$env:PYTHONUTF8 = "1"
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\ruff.exe format --check src tests
.venv\Scripts\mypy.exe --strict src tests
.venv\Scripts\pytest.exe --cov=src/vram_sizer --cov-report=term-missing --cov-fail-under=90
.venv\Scripts\pip-audit.exe --local --skip-editable
```

## Adding a Built-In Model Preset

1. Verify published `config.json` values (`num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim` or `hidden_size // num_attention_heads`, `max_position_embeddings`, and exact parameter count in billions).
2. Add the preset entry in `src/vram_sizer/presets.json`.
3. Add a deterministic math verification test in `tests/test_estimator.py`.
4. Keep runtime dependencies at **zero** (Python standard library only).
