"""vram-sizer: Deterministic, zero-dependency local LLM VRAM & KV-cache estimator."""

from __future__ import annotations

__version__ = "0.1.0"

from vram_sizer.estimator import (
    KV_BYTES_PER_ELEMENT,
    WEIGHT_BYTES_PER_PARAM,
    calculate_vram,
    evaluate_matrix,
    list_presets,
    load_architecture,
    load_preset,
)
from vram_sizer.models import (
    ExitCode,
    MatrixRow,
    ModelArchitecture,
    ValidationError,
    VramBreakdown,
)

__all__ = [
    "KV_BYTES_PER_ELEMENT",
    "WEIGHT_BYTES_PER_PARAM",
    "ExitCode",
    "MatrixRow",
    "ModelArchitecture",
    "ValidationError",
    "VramBreakdown",
    "__version__",
    "calculate_vram",
    "evaluate_matrix",
    "list_presets",
    "load_architecture",
    "load_preset",
]
