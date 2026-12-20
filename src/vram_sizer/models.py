"""Immutable data models for vram-sizer."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from vram_sizer.redactor import redact_text

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024


class ExitCode(IntEnum):
    """CLI process exit codes."""

    CLEAN = 0
    OVER_LIMIT = 1
    ERROR = 2


class ValidationError(ValueError):
    """Raised when CLI inputs, quantizations, or model architectures are invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(redact_text(message))


@dataclass(frozen=True)
class ModelArchitecture:
    """Transformer architecture parameters needed for exact VRAM & KV-cache sizing."""

    name: str
    display_name: str
    params_billions: float
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    max_context: int | None = None
    source: str = "preset"


@dataclass(frozen=True)
class VramBreakdown:
    """Deterministic VRAM allocation breakdown in bytes, MiB, and GiB."""

    model_name: str
    display_name: str
    params_billions: float
    weight_quant: str
    kv_quant: str
    context_length: int
    batch_size: int
    kv_bytes_per_token: int
    weight_bytes: int
    kv_cache_bytes: int
    cuda_overhead_bytes: int
    total_bytes: int
    vram_limit_gib: float | None = None
    max_safe_context: int | None = None

    @property
    def weight_mib(self) -> float:
        return self.weight_bytes / MIB

    @property
    def kv_cache_mib(self) -> float:
        return self.kv_cache_bytes / MIB

    @property
    def cuda_overhead_mib(self) -> float:
        return self.cuda_overhead_bytes / MIB

    @property
    def total_mib(self) -> float:
        return self.total_bytes / MIB

    @property
    def weight_gib(self) -> float:
        return self.weight_bytes / GIB

    @property
    def kv_cache_gib(self) -> float:
        return self.kv_cache_bytes / GIB

    @property
    def cuda_overhead_gib(self) -> float:
        return self.cuda_overhead_bytes / GIB

    @property
    def total_gib(self) -> float:
        return self.total_bytes / GIB

    @property
    def fits(self) -> bool | None:
        if self.vram_limit_gib is None:
            return None
        return self.total_gib <= self.vram_limit_gib

    @property
    def headroom_gib(self) -> float | None:
        if self.vram_limit_gib is None:
            return None
        return self.vram_limit_gib - self.total_gib


@dataclass(frozen=True)
class MatrixRow:
    """Single context-length evaluation row in a scaling matrix."""

    context_length: int
    breakdown: VramBreakdown
