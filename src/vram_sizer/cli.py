"""Command-line interface for vram-sizer."""

from __future__ import annotations

import argparse
import contextlib
import sys
from collections.abc import Sequence

from vram_sizer import __version__
from vram_sizer.estimator import (
    KV_BYTES_PER_ELEMENT,
    WEIGHT_BYTES_PER_PARAM,
    calculate_vram,
    evaluate_matrix,
    list_presets,
    load_architecture,
)
from vram_sizer.formatters import (
    render_eval_json,
    render_eval_table,
    render_matrix_json,
    render_matrix_table,
    render_presets_json,
    render_presets_table,
)
from vram_sizer.models import ExitCode, ValidationError
from vram_sizer.redactor import redact_text


def configure_utf8_streams() -> None:
    """Ensure stdout/stderr emit UTF-8 cleanly on Windows cp1252 consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with contextlib.suppress(OSError):
                reconfigure(encoding="utf-8", errors="replace")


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
    eval_p.add_argument(
        "-m",
        "--model",
        required=True,
        help="Built-in preset slug (e.g., llama-3-8b, qwen-2.5-32b) or path to model JSON.",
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
        default="fp16",
        help=f"Weight quantization ({', '.join(WEIGHT_BYTES_PER_PARAM)}; default: fp16).",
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
    mat_p.add_argument(
        "-m",
        "--model",
        required=True,
        help="Built-in preset slug or path to model JSON.",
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
        default="q4_k_m",
        help=f"Weight quantization ({', '.join(WEIGHT_BYTES_PER_PARAM)}; default: q4_k_m).",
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

    # version subcommand
    subparsers.add_parser("version", help="Print the installed vram-sizer version.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning clean POSIX/Windows exit codes (0, 1, 2)."""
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

    if args.subcommand == "presets":
        presets = list_presets()
        print(render_presets_json(presets) if as_json else render_presets_table(presets))
        return int(ExitCode.CLEAN)

    try:
        if args.subcommand == "eval":
            arch = load_architecture(args.model, params_override=args.params)
            if verbose:
                print(
                    f"[debug] loaded {arch.name} from {arch.source}",
                    file=sys.stderr,
                )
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
                weight_quant=args.weight_quant,
                kv_quant=args.kv_quant,
                cuda_overhead_mib=args.cuda_overhead,
                vram_limit_gib=args.vram_limit,
            )
            print(
                render_eval_json(breakdown, tool_version=__version__)
                if as_json
                else render_eval_table(breakdown, tool_version=__version__)
            )
            if breakdown.fits is False:
                return int(ExitCode.OVER_LIMIT)
            return int(ExitCode.CLEAN)

        if args.subcommand == "matrix":
            arch = load_architecture(args.model, params_override=args.params)
            if verbose:
                print(
                    f"[debug] matrix for {arch.name} from {arch.source}",
                    file=sys.stderr,
                )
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
                weight_quant=args.weight_quant,
                kv_quant=args.kv_quant,
                cuda_overhead_mib=args.cuda_overhead,
                vram_limit_gib=args.vram_limit,
            )
            print(
                render_matrix_json(rows, tool_version=__version__)
                if as_json
                else render_matrix_table(rows, tool_version=__version__)
            )
            if args.vram_limit is not None and not any(r.breakdown.fits for r in rows):
                return int(ExitCode.OVER_LIMIT)
            return int(ExitCode.CLEAN)
    except ValidationError as exc:
        print(f"ERROR: {redact_text(str(exc))}", file=sys.stderr)
        return int(ExitCode.ERROR)

    parser.print_help()
    return int(ExitCode.CLEAN)


if __name__ == "__main__":
    raise SystemExit(main())
