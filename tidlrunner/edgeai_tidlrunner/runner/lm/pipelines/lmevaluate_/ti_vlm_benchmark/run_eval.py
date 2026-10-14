#!/usr/bin/env python3
"""
Entry script for benchmarking ONNX VLMs on lmms-eval tasks.

Registers the ``onnx_vlm`` backend into lmms-eval's model registry, then
delegates evaluation to lmms-eval's standard dispatcher.

Output layout::

    eval_results/
      vlm/<model_family>/onnx/<variant>/<task>/run_YYYYMMDD_HHMMSS/
        *_results.json
        *_samples_<task>.jsonl   (when --log_samples)

Usage
-----
    # Direct CLI
    python ti_vlm_benchmark/run_eval.py \\
        --model_dir path/to/onnx_model \\
        --tasks mme --batch_size 1 --log_samples

    # Config file (all settings from YAML, CLI overrides win)
    python ti_vlm_benchmark/run_eval.py --config vlm_settings.yaml

    # Config + CLI override
    python ti_vlm_benchmark/run_eval.py --config vlm_settings.yaml --tasks mmbench --limit 100
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

# Ensure repo root is on sys.path so ti_vlm_benchmark and ti_benchmark_common
# are importable when run directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Register onnx_vlm into lmms-eval's MODEL_REGISTRY_V2 before any evaluation
# call.  The registry is populated at import time; external backends must be
# injected via register_manifest().
from lmms_eval.models import MODEL_REGISTRY_V2  # noqa: E402
from lmms_eval.models.registry_v2 import ModelManifest  # noqa: E402

MODEL_REGISTRY_V2.register_manifest(
    ModelManifest(
        model_id="onnx_vlm",
        chat_class_path="ti_vlm_benchmark.backends.onnx_vlm.OnnxVLMModel",
    ),
    overwrite=True,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark an ONNX VLM using lmms-eval.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    cfg_grp = parser.add_argument_group("Config")
    cfg_grp.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help="YAML config file (vlm_settings.yaml). CLI args override YAML values.",
    )

    model_grp = parser.add_argument_group("Model")
    model_grp.add_argument(
        "--model_dir",
        default=None,
        metavar="PATH",
        help="Path to the ONNX model directory.",
    )
    model_grp.add_argument(
        "--execution_provider",
        default="CUDAExecutionProvider",
        metavar="EP",
        help="ORT execution provider (e.g. CUDAExecutionProvider, CPUExecutionProvider).",
    )
    model_grp.add_argument(
        "--device_id",
        type=int,
        default=0,
        metavar="N",
        help="GPU device index.",
    )
    model_grp.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        metavar="T",
        help="Sampling temperature (0.0 = greedy).",
    )
    model_grp.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        metavar="N",
        help="Maximum tokens to generate per response.",
    )
    model_grp.add_argument(
        "--min_pixels",
        type=int,
        default=None,
        metavar="N",
        help="Minimum image pixels (model-specific; omit to use model default).",
    )
    model_grp.add_argument(
        "--max_pixels",
        type=int,
        default=None,
        metavar="N",
        help="Maximum image pixels (model-specific; omit to use model default).",
    )
    model_grp.add_argument(
        "--model_name",
        default=None,
        metavar="NAME",
        help="Model family name for the output directory. Auto-detected if omitted.",
    )
    model_grp.add_argument(
        "--variant",
        default=None,
        metavar="PREC",
        help="Precision/variant label for the output directory (e.g. fp16, int8). "
             "Auto-detected from model_dir name.",
    )

    eval_grp = parser.add_argument_group("Evaluation")
    eval_grp.add_argument(
        "--tasks",
        default=None,
        metavar="TASK[,TASK,...]",
        help="Comma-separated lmms-eval task names (e.g. mme, mmbench, seedbench).",
    )
    eval_grp.add_argument(
        "--batch_size",
        type=int,
        default=1,
        metavar="N",
        help="Batch size for evaluation.",
    )
    eval_grp.add_argument(
        "--limit",
        type=float,
        default=None,
        metavar="N_OR_FRAC",
        help="Limit samples per task. Integer = absolute count; float < 1.0 = fraction.",
    )

    out_grp = parser.add_argument_group("Output")
    out_grp.add_argument(
        "--output_root",
        default="eval_results",
        metavar="DIR",
        help="Root directory for all results.",
    )
    out_grp.add_argument(
        "--log_samples",
        action="store_true",
        default=False,
        help="Save per-sample outputs to JSONL alongside results.",
    )
    out_grp.add_argument(
        "--verbosity",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity.",
    )

    return parser


def _apply_config(args: argparse.Namespace, parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Load YAML config and merge: YAML fills gaps, CLI args override."""
    from ti_benchmark_common.config_loader import load_config, merge_cli_over_config
    config = load_config(args.config)
    merged = merge_cli_over_config(config, args, parser)
    for key, val in merged.items():
        if hasattr(args, key):
            setattr(args, key, val)
    return args


def _build_output_path(args: argparse.Namespace) -> str:
    """Build the structured output directory path and create it."""
    from ti_benchmark_common.path_utils import resolve_model_family, resolve_variant

    model_dir = Path(args.model_dir).resolve()
    family  = resolve_model_family(model_dir, args.model_name)
    variant = resolve_variant(model_dir, args.variant)

    tasks = args.tasks or "unknown_task"
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    task_dir = task_list[0] if len(task_list) == 1 else "multi_task"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = (
        Path(args.output_root)
        / "vlm" / family / "onnx" / variant / task_dir
        / f"run_{timestamp}"
    )
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def _build_lmms_argv(args: argparse.Namespace, output_path: str) -> list[str]:
    """Build the sys.argv list that lmms-eval's dispatcher will parse."""
    from ti_benchmark_common.config_loader import build_vlm_model_args

    # Build model_args from the flat model-related args
    model_cfg = {
        "model_dir": args.model_dir,
        "temperature": args.temperature,
        "execution_provider": args.execution_provider,
        "device_id": args.device_id,
        "max_new_tokens": args.max_new_tokens,
    }
    if args.min_pixels is not None:
        model_cfg["min_pixels"] = args.min_pixels
    if args.max_pixels is not None:
        model_cfg["max_pixels"] = args.max_pixels

    argv = [
        "--model", "onnx_vlm",
        "--model_args", build_vlm_model_args(model_cfg),
        "--tasks", args.tasks,
        "--batch_size", str(args.batch_size),
        "--output_path", output_path,
    ]
    if args.limit is not None:
        argv += ["--limit", str(args.limit)]
    if args.log_samples:
        argv.append("--log_samples")
    if args.verbosity != "INFO":
        argv += ["--verbosity", args.verbosity]
    return argv


def main(args: argparse.Namespace | None = None) -> int:
    parser = _build_parser()

    if args is None:
        args = parser.parse_args()

    if args.config:
        args = _apply_config(args, parser)

    if not args.model_dir:
        parser.error("--model_dir is required (path to ONNX model directory).")

    if not args.tasks:
        parser.error("--tasks is required.")

    output_path = _build_output_path(args)
    print(f"[run_eval] Output path: {output_path}", flush=True)

    lmms_argv = _build_lmms_argv(args, output_path)
    sys.argv = [sys.argv[0]] + lmms_argv

    from lmms_eval.cli.dispatch import main as lmms_main
    return lmms_main() or 0


if __name__ == "__main__":
    sys.exit(main())
