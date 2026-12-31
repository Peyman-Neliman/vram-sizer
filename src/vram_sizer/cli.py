"""Command-line interface for vram-sizer."""

from __future__ import annotations

import argparse
import contextlib
import errno
import os
import sys
import traceback
from collections.abc import Sequence

from vram_sizer import __version__
from vram_sizer.estimator import (
    KV_BYTES_PER_ELEMENT,
    WEIGHT_BYTES_PER_PARAM,
    calculate_vram,
    evaluate_matrix,
    list_presets,
    load_architecture,
    parse_gpu_spec,
)
from vram_sizer.formatters import (
    render_eval_json,
    render_eval_table,
    render_matrix_json,
    render_matrix_table,
    render_presets_json,
    render_presets_table,
)
from vram_sizer.models import (
    Diagnostic,
    ExitCode,
    MatrixRow,
    ModelArchitecture,
    ValidationError,
    VramBreakdown,
)
from vram_sizer.redactor import redact_text, sanitize_label


def configure_utf8_streams() -> None:
    """Ensure stdout/stderr emit UTF-8 cleanly on Windows cp1252 consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with contextlib.suppress(OSError):
                reconfigure(encoding="utf-8", errors="replace")


def _add_v020_flags(sub: argparse.ArgumentParser) -> None:
    """Concurrency, expert-offload and n-gram flags shared by `eval` and `matrix`."""
    sub.add_argument(
        "--parallel-slots",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Concurrent server slots (llama.cpp -np, OLLAMA_NUM_PARALLEL, vLLM --max-num-seqs); "
            "each slot adds its own recurrent state. Use instead of --batch-size."
        ),
    )
    sub.add_argument(
        "--context-scope",
        choices=("per-slot", "total"),
        default=None,
        help=(
            "With --parallel-slots: the context is per slot (Ollama num_ctx, vLLM; default) "
            "or one pool shared by all slots (llama.cpp -c)."
        ),
    )
    offload = sub.add_mutually_exclusive_group()
    offload.add_argument(
        "--cpu-moe",
        action="store_true",
        help="Keep every routed MoE expert in system RAM (llama.cpp --cpu-moe).",
    )
    offload.add_argument(
        "--n-cpu-moe",
        type=int,
        default=None,
        metavar="N",
        help="Keep the routed experts of N MoE layers in system RAM (llama.cpp --n-cpu-moe).",
    )
    sub.add_argument(
        "--ngram-table",
        choices=("host", "gpu"),
        default=None,
        help="Where an n-gram embedding table (Qwen4 engram) lives (default: host, not in VRAM).",
    )
    sub.add_argument(
        "--gpus",
        default=None,
        metavar="SPEC",
        help=(
            "Multi-GPU VRAM capacities in GiB (e.g. '2x24' or '16,12'); splits layers across GPUs."
        ),
    )
    sub.add_argument(
        "--warn-shared-vram",
        action="store_true",
        help="Emit VS-W107 if VRAM utilization exceeds 90%% (Windows WDDM shared-VRAM risk).",
    )


def _cpu_moe_layers(args: argparse.Namespace, arch: ModelArchitecture) -> int | None:
    if args.cpu_moe:
        return arch.moe.moe_layers if arch.moe is not None else 1  # 1 -> clean VS-E103
    layers: int | None = args.n_cpu_moe
    return layers


def _print_warnings(b: VramBreakdown) -> None:
    for diagnostic in b.warnings:
        print(diagnostic.render(), file=sys.stderr)


def _print_matrix_warnings(rows: Sequence[MatrixRow]) -> None:
    """Print each warning once. VS-W107 depends on the context, so name the first row it hits."""
    seen: set[str] = set()
    for row in rows:
        for diagnostic in row.breakdown.warnings:
            identity, message = diagnostic.message, diagnostic.message
            if diagnostic.code == "VS-W107":
                identity = diagnostic.code
                message = f"from context {row.context_length:,} up, {message}"
            if identity not in seen:
                seen.add(identity)
                print(Diagnostic(diagnostic.code, message).render(), file=sys.stderr)


def _is_closed_pipe(exc: OSError) -> bool:
    """Windows reports a reader that went away as EINVAL instead of EPIPE."""
    return isinstance(exc, BrokenPipeError) or (os.name == "nt" and exc.errno == errno.EINVAL)


def _discard_stdout() -> None:
    """Point stdout at the null device so the interpreter's exit flush cannot fail again."""
    with contextlib.suppress(OSError, ValueError):
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


def _debug_architecture(arch: ModelArchitecture) -> None:
    parts = [f"kv_layers={arch.kv_layers}/{arch.num_layers}"]
    if arch.hybrid is not None:
        parts.append(f"recurrent_state={arch.hybrid.recurrent_state_bytes_per_seq} B/seq")
    if arch.moe is not None:
        parts.append(
            f"experts={arch.moe.num_experts} top_k={arch.moe.experts_per_token} "
            f"expert_params={arch.moe.expert_params_billions:.3f}B"
        )
    if arch.host_params_billions > 0.0:
        parts.append(f"host_params={arch.host_params_billions:.3f}B")
    print(f"[debug] architecture: {' '.join(parts)}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vram-sizer",
        description=(
            "Deterministic, zero-dependency CLI for estimating local LLM VRAM, "
            "KV-cache growth, and safe context headroom (GGUF/FP16/Q8/Q4)."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"vram-sizer {__version__}",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="global_json",
        help="Emit machine-readable JSON instead of terminal tables.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        dest="global_verbose",
        help="Enable diagnostic details on stderr.",
    )

    subparsers = parser.add_subparsers(dest="subcommand")

    # eval subcommand
    eval_p = subparsers.add_parser(
        "eval",
        help="Estimate VRAM for a single model, context length, quantization, and batch size.",
    )
    eval_src = eval_p.add_mutually_exclusive_group(required=True)
    eval_src.add_argument(
        "-m",
        "--model",
        help="Built-in preset slug (e.g., llama-3-8b, qwen-2.5-32b), model JSON, or .gguf file.",
    )
    eval_src.add_argument(
        "--gguf",
        metavar="FILE",
        help="Path to a GGUF v2/v3 model file (reads header and tensor descriptors only).",
    )
    eval_p.add_argument(
        "-c",
        "--context",
        type=int,
        default=4096,
        help="Context length in tokens (default: 4096).",
    )
    eval_p.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=1,
        help="Concurrent batch size (default: 1).",
    )
    eval_p.add_argument(
        "-w",
        "--weight-quant",
        default=None,
        help=(
            f"Weight quantization ({', '.join(WEIGHT_BYTES_PER_PARAM)}, gguf; "
            "default: exact GGUF bytes for .gguf files, fp16 otherwise)."
        ),
    )
    eval_p.add_argument(
        "-k",
        "--kv-quant",
        default="fp16",
        help=f"KV-cache quantization ({', '.join(KV_BYTES_PER_ELEMENT)}; default: fp16).",
    )
    eval_p.add_argument(
        "--cuda-overhead",
        type=float,
        default=1024.0,
        help="Fixed CUDA/runtime activation overhead in MiB (default: 1024.0).",
    )
    eval_p.add_argument(
        "--vram-limit",
        type=float,
        default=None,
        help="Optional GPU VRAM ceiling in GiB (exits 1 if exceeded).",
    )
    eval_p.add_argument(
        "--params",
        type=float,
        default=None,
        help="Optional parameter count override in billions (useful for HF config.json).",
    )
    _add_v020_flags(eval_p)
    eval_p.add_argument(
        "--json",
        action="store_true",
        dest="sub_json",
        help="Emit machine-readable JSON.",
    )
    eval_p.add_argument(
        "--verbose",
        action="store_true",
        dest="sub_verbose",
        help="Enable diagnostic details on stderr.",
    )

    # matrix subcommand
    mat_p = subparsers.add_parser(
        "matrix",
        help="Generate a context-length VRAM scaling matrix and safe context headroom.",
    )
    mat_src = mat_p.add_mutually_exclusive_group(required=True)
    mat_src.add_argument(
        "-m",
        "--model",
        help="Built-in preset slug, path to model JSON, or .gguf file.",
    )
    mat_src.add_argument(
        "--gguf",
        metavar="FILE",
        help="Path to a GGUF v2/v3 model file (reads header and tensor descriptors only).",
    )
    mat_p.add_argument(
        "--min-context",
        type=int,
        default=2048,
        help="Starting context length in tokens (default: 2048).",
    )
    mat_p.add_argument(
        "--max-context",
        type=int,
        default=131072,
        help="Maximum context length in tokens (default: 131072).",
    )
    mat_p.add_argument(
        "--step",
        default="x2",
        help="Geometric multiplier (e.g., 'x2') or linear token step (default: x2).",
    )
    mat_p.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=1,
        help="Concurrent batch size (default: 1).",
    )
    mat_p.add_argument(
        "-w",
        "--weight-quant",
        default=None,
        help=(
            f"Weight quantization ({', '.join(WEIGHT_BYTES_PER_PARAM)}, gguf; "
            "default: exact GGUF bytes for .gguf files, q4_k_m otherwise)."
        ),
    )
    mat_p.add_argument(
        "-k",
        "--kv-quant",
        default="fp16",
        help=f"KV-cache quantization ({', '.join(KV_BYTES_PER_ELEMENT)}; default: fp16).",
    )
    mat_p.add_argument(
        "--cuda-overhead",
        type=float,
        default=1024.0,
        help="Fixed CUDA/runtime activation overhead in MiB (default: 1024.0).",
    )
    mat_p.add_argument(
        "--vram-limit",
        type=float,
        default=None,
        help="Target GPU VRAM limit in GiB (e.g., 12, 16, 24).",
    )
    mat_p.add_argument(
        "--params",
        type=float,
        default=None,
        help="Optional parameter count override in billions.",
    )
    _add_v020_flags(mat_p)
    mat_p.add_argument(
        "--json",
        action="store_true",
        dest="sub_json",
        help="Emit machine-readable JSON.",
    )
    mat_p.add_argument(
        "--verbose",
        action="store_true",
        dest="sub_verbose",
        help="Enable diagnostic details on stderr.",
    )

    # presets subcommand
    pre_p = subparsers.add_parser("presets", help="List bundled open-weight model presets.")
    pre_p.add_argument(
        "--json",
        action="store_true",
        dest="sub_json",
        help="Emit machine-readable JSON.",
    )
    pre_p.add_argument(
        "--extended",
        action="store_true",
        help="Include hybrid-attention, MoE and host-memory details.",
    )

    # version subcommand
    subparsers.add_parser("version", help="Print the installed vram-sizer version.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning clean POSIX/Windows exit codes (0, 1, 2)."""
    try:
        code = _run(argv)
        # stdout is block-buffered on a pipe: flush here, or a closed reader only surfaces at
        # interpreter shutdown as exit code 120 plus an "Exception ignored" message.
        sys.stdout.flush()
        return code
    except OSError as exc:
        if not _is_closed_pipe(exc):
            raise
        _discard_stdout()
        return int(ExitCode.ERROR)


def _run(argv: Sequence[str] | None) -> int:
    configure_utf8_streams()
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else int(ExitCode.ERROR)

    as_json = bool(getattr(args, "global_json", False) or getattr(args, "sub_json", False))
    verbose = bool(getattr(args, "global_verbose", False) or getattr(args, "sub_verbose", False))

    if args.subcommand == "version":
        print(f"vram-sizer {__version__}")
        return int(ExitCode.CLEAN)

    try:
        if args.subcommand == "presets":
            presets = list_presets()
            extended = bool(args.extended)
            print(
                render_presets_json(presets, extended=extended)
                if as_json
                else render_presets_table(presets, extended=extended)
            )
            return int(ExitCode.CLEAN)

        if args.subcommand == "eval":
            target = args.gguf if args.gguf is not None else args.model
            arch = load_architecture(
                target,
                params_override=args.params,
                require_gguf=args.gguf is not None,
            )
            gpu_limits = parse_gpu_spec(args.gpus) if args.gpus is not None else None
            wq = args.weight_quant
            if wq is None:
                wq = "gguf" if arch.gguf is not None else "fp16"
            if verbose:
                print(
                    f"[debug] loaded {arch.name} from {arch.source}",
                    file=sys.stderr,
                )
                if arch.hybrid is not None or arch.moe is not None or arch.host_params_billions:
                    _debug_architecture(arch)
            if arch.max_context is not None and args.context > arch.max_context:
                print(
                    f"WARNING: context {args.context:,} exceeds {arch.name}'s trained maximum "
                    f"of {arch.max_context:,} tokens; the estimate is memory-only and the "
                    "model may not run at this length.",
                    file=sys.stderr,
                )
            breakdown = calculate_vram(
                arch,
                context_length=args.context,
                batch_size=args.batch_size,
                weight_quant=wq,
                kv_quant=args.kv_quant,
                cuda_overhead_mib=args.cuda_overhead,
                vram_limit_gib=args.vram_limit,
                parallel_slots=args.parallel_slots,
                context_scope=args.context_scope,
                cpu_moe_layers=_cpu_moe_layers(args, arch),
                ngram_table=args.ngram_table,
                gpu_limits=gpu_limits,
                warn_shared_vram=bool(args.warn_shared_vram),
            )
            _print_warnings(breakdown)
            print(
                render_eval_json(breakdown, tool_version=__version__)
                if as_json
                else render_eval_table(breakdown, tool_version=__version__)
            )
            if breakdown.fits is False:
                return int(ExitCode.OVER_LIMIT)
            return int(ExitCode.CLEAN)

        if args.subcommand == "matrix":
            target = args.gguf if args.gguf is not None else args.model
            arch = load_architecture(
                target,
                params_override=args.params,
                require_gguf=args.gguf is not None,
            )
            gpu_limits = parse_gpu_spec(args.gpus) if args.gpus is not None else None
            wq = args.weight_quant
            if wq is None:
                wq = "gguf" if arch.gguf is not None else "q4_k_m"
            if verbose:
                print(
                    f"[debug] matrix for {arch.name} from {arch.source}",
                    file=sys.stderr,
                )
                if arch.hybrid is not None or arch.moe is not None or arch.host_params_billions:
                    _debug_architecture(arch)
            if arch.max_context is not None and args.max_context > arch.max_context:
                print(
                    f"WARNING: rows above {arch.max_context:,} tokens exceed {arch.name}'s "
                    "trained maximum context; pass --max-context to trim them.",
                    file=sys.stderr,
                )
            rows = evaluate_matrix(
                arch,
                min_context=args.min_context,
                max_context=args.max_context,
                step_spec=args.step,
                batch_size=args.batch_size,
                weight_quant=wq,
                kv_quant=args.kv_quant,
                cuda_overhead_mib=args.cuda_overhead,
                vram_limit_gib=args.vram_limit,
                parallel_slots=args.parallel_slots,
                context_scope=args.context_scope,
                cpu_moe_layers=_cpu_moe_layers(args, arch),
                ngram_table=args.ngram_table,
                gpu_limits=gpu_limits,
                warn_shared_vram=bool(args.warn_shared_vram),
            )
            _print_matrix_warnings(rows)
            print(
                render_matrix_json(rows, tool_version=__version__)
                if as_json
                else render_matrix_table(rows, tool_version=__version__)
            )
            if (args.vram_limit is not None or gpu_limits is not None) and not any(
                r.breakdown.fits for r in rows
            ):
                return int(ExitCode.OVER_LIMIT)
            return int(ExitCode.CLEAN)
    except ValidationError as exc:
        print(f"ERROR: {redact_text(str(exc))}", file=sys.stderr)
        return int(ExitCode.ERROR)
    except Exception as exc:
        if isinstance(exc, OSError) and _is_closed_pipe(exc):
            raise
        # Last-resort guard: a traceback leaks home paths from frame filenames and exits 1,
        # which callers read as "does not fit". Report a redacted one-liner and exit 2.
        detail = sanitize_label(str(exc), max_chars=300)
        print(f"ERROR: unexpected {type(exc).__name__}: {detail} [VS-E109]", file=sys.stderr)
        if verbose:
            print(redact_text(traceback.format_exc()), file=sys.stderr)
        return int(ExitCode.ERROR)

    parser.print_help()
    return int(ExitCode.CLEAN)


if __name__ == "__main__":
    raise SystemExit(main())
