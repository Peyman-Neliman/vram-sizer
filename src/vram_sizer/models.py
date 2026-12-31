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
class Diagnostic:
    """A stable, ID-tagged warning attached to an architecture or estimate (e.g. VS-W101)."""

    code: str
    message: str

    def render(self) -> str:
        return f"WARNING: {redact_text(self.message)} [{self.code}]"


@dataclass(frozen=True)
class HybridLayout:
    """Hybrid attention: only `kv_layers` keep a per-token KV-cache.

    The `recurrent_layers` (linear attention / Gated DeltaNet / SSM) keep a fixed-size
    state per sequence instead. llama.cpp stores that state in f32 whatever --kv-quant
    says and allocates one copy per parallel slot.
    """

    kv_layers: int
    recurrent_layers: int
    recurrent_state_bytes_per_seq: int
    indexer_kv_heads: int = 0
    indexer_head_dim: int = 0


@dataclass(frozen=True)
class MoESpec:
    """Mixture-of-Experts layout. Every routed expert stays resident unless offloaded."""

    num_experts: int
    experts_per_token: int
    shared_experts: int
    moe_layers: int
    expert_params_billions: float
    active_params_billions: float | None = None

    @property
    def active_expert_params_billions(self) -> float:
        """Routed-expert weights read per token: drives speed/bandwidth, not resident VRAM."""
        return self.expert_params_billions * self.experts_per_token / self.num_experts


@dataclass(frozen=True)
class GgufInfo:
    """Metadata and exact tensor sizing extracted from a GGUF v2/v3 header."""

    version: int
    endian: str
    architecture: str
    file_type: int | None
    file_type_name: str | None
    tensor_count: int
    total_params: int
    exact_weight_bytes: int
    data_offset: int
    split_count: int = 1
    split_index: int = 0
    has_chat_template: bool = False
    suspicious_chat_template: bool = False
    # Exact bytes of the routed-expert tensors (they are often quantized lower than the rest).
    expert_weight_bytes: int = 0
    # False when the file cannot prove its size: unknown tensor types without their payload.
    weights_known: bool = True
    # False when the parameter count covers one shard of a split model only.
    params_known: bool = True


@dataclass(frozen=True)
class GpuSplit:
    """Per-GPU allocation produced by multi-GPU `--gpus` planning."""

    gpu_index: int
    limit_gib: float
    layers: int
    weight_bytes: int
    kv_cache_bytes: int
    cuda_overhead_bytes: int
    total_bytes: int

    @property
    def total_gib(self) -> float:
        return self.total_bytes / GIB

    @property
    def headroom_gib(self) -> float:
        return self.limit_gib - self.total_gib

    @property
    def fits(self) -> bool:
        return self.total_gib <= self.limit_gib

    @property
    def utilization_pct(self) -> float:
        if self.limit_gib <= 0.0:
            return 100.0
        return (self.total_gib / self.limit_gib) * 100.0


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
    # v0.2.0 additions; the defaults reproduce the v0.1.x dense-transformer model exactly.
    hybrid: HybridLayout | None = None
    moe: MoESpec | None = None
    host_params_billions: float = 0.0
    revision: str | None = None
    notes: tuple[Diagnostic, ...] = ()
    # v0.3.0 additions
    gguf: GgufInfo | None = None

    @property
    def kv_layers(self) -> int:
        """Layers that keep a per-token KV-cache."""
        return self.hybrid.kv_layers if self.hybrid is not None else self.num_layers

    @property
    def is_extended(self) -> bool:
        """True when the v0.1.x formula cannot describe this model's memory faithfully.

        MoE metadata read from a user's config only feeds guards and --cpu-moe math, so
        output for configs that v0.1.x already accepted keeps its v0.1.x shape.
        """
        return (
            self.hybrid is not None
            or self.host_params_billions > 0.0
            or self.gguf is not None
            or (self.moe is not None and self.source == "preset")
        )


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
    # v0.2.0 additions. `batch_size` stays the multiplier of `context_length *
    # kv_bytes_per_token`, and `kv_cache_bytes` also holds the recurrent state, so
    # `total_bytes == weight_bytes + kv_cache_bytes + cuda_overhead_bytes` still holds.
    architecture: ModelArchitecture | None = None
    parallel_slots: int | None = None
    context_scope: str | None = None
    sequences: int = 1
    indexer_kv_bytes_per_token: int = 0
    recurrent_state_bytes: int = 0
    cpu_moe_layers: int = 0
    offloaded_expert_bytes: int = 0
    ngram_table_bytes: int = 0
    ngram_on_gpu: bool = False
    warnings: tuple[Diagnostic, ...] = ()
    # v0.3.0 additions
    gpu_splits: tuple[GpuSplit, ...] = ()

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
        if self.gpu_splits:
            return all(g.fits for g in self.gpu_splits)
        if self.vram_limit_gib is None:
            return None
        return self.total_gib <= self.vram_limit_gib

    @property
    def headroom_gib(self) -> float | None:
        if self.vram_limit_gib is None:
            return None
        return self.vram_limit_gib - self.total_gib

    @property
    def attention_kv_bytes(self) -> int:
        """Per-token KV-cache only (excludes the constant recurrent state)."""
        return self.kv_cache_bytes - self.recurrent_state_bytes

    @property
    def host_bytes(self) -> int:
        """Weights kept in system RAM / on disk, not counted in any VRAM figure."""
        table = 0 if self.ngram_on_gpu else self.ngram_table_bytes
        return self.offloaded_expert_bytes + table

    @property
    def has_extensions(self) -> bool:
        """True when output needs the schema 1.1 `extensions` block."""
        return (
            (self.architecture is not None and self.architecture.is_extended)
            or self.parallel_slots is not None
            or self.cpu_moe_layers > 0
            or self.ngram_on_gpu
            or bool(self.gpu_splits)
            # Opt-in `--warn-shared-vram`: without this the JSON would drop the warning.
            or any(d.code == "VS-W107" for d in self.warnings)
        )


@dataclass(frozen=True)
class MatrixRow:
    """Single context-length evaluation row in a scaling matrix."""

    context_length: int
    breakdown: VramBreakdown
