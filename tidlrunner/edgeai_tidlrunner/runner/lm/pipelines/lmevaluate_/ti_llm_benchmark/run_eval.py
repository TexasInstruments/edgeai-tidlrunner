#!/usr/bin/env python3
"""
Entry script for benchmarking ONNX LLMs on lm-evaluation-harness tasks.

Supports all loglikelihood-based tasks (mmlu, arc_easy, arc_challenge,
hellaswag, winogrande, boolq, piqa, openbookqa, etc.) and generative tasks
(gsm8k, humaneval, mbpp).

Output layout::

    eval_results/
      llm/<model_family>/onnx/<variant>/<task_slug>/run_YYYYMMDD_HHMMSS/
        results_{N}shot.json    ← full lm-eval results dict
        run_config.json         ← model, tasks, hyperparams, timestamp

Usage
-----
    # Direct CLI
    python ti_llm_benchmark/run_eval.py \\
        --model path/to/Llama-3.2-1B/fp16/model.onnx \\
        --tasks mmlu --num_fewshot 5 --batch_size 4

    # Config file (all settings from YAML, CLI overrides win)
    python ti_llm_benchmark/run_eval.py --config llm_settings.yaml

    # Config + CLI override
    python ti_llm_benchmark/run_eval.py --config llm_settings.yaml --tasks arc_easy --limit 10
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import sys
from pathlib import Path

# Ensure the repo root is on sys.path so that `ti_llm_benchmark` and
# `ti_benchmark_common` are importable when run directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ---------------------------------------------------------------------------
# Auto-discover cuDNN shared libraries so onnxruntime-gpu can load them.
#
# onnxruntime-gpu requires libcudnn.so.9 at runtime, but the nvidia-cudnn-cu12
# wheel installs it inside site-packages which is NOT on LD_LIBRARY_PATH by
# default.  We search common locations, set LD_LIBRARY_PATH, and re-exec the
# process before any ORT import.
# ---------------------------------------------------------------------------
def _ensure_cudnn_on_path() -> None:
    import ctypes
    import glob

    for soname in ("libcudnn.so.9", "libcudnn.so.8", "libcudnn.so"):
        try:
            ctypes.CDLL(soname)
            return
        except OSError:
            pass

    home = Path.home()
    search_patterns = [
        str(home / ".pyenv/versions/*/lib/python*/site-packages/nvidia/cudnn/lib"),
        str(home / ".pyenv/versions/*/envs/*/lib/python*/site-packages/nvidia/cudnn/lib"),
        str(home / "miniconda*/envs/*/lib/python*/site-packages/nvidia/cudnn/lib"),
        str(home / "anaconda*/envs/*/lib/python*/site-packages/nvidia/cudnn/lib"),
        str(home / "mambaforge/envs/*/lib/python*/site-packages/nvidia/cudnn/lib"),
        str(home / "*/lib/python*/site-packages/nvidia/cudnn/lib"),
        "/usr/local/cuda/lib64",
        "/usr/local/cuda*/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
    ]

    for pattern in search_patterns:
        for lib_dir in sorted(glob.glob(pattern), reverse=True):
            lib_dir_path = Path(lib_dir).resolve()
            if not any(lib_dir_path.glob("libcudnn.so*")):
                continue
            lib_dir_str = str(lib_dir_path)
            current_ld = os.environ.get("LD_LIBRARY_PATH", "")
            if lib_dir_str in current_ld:
                return
            os.environ["LD_LIBRARY_PATH"] = (
                lib_dir_str + (":" + current_ld if current_ld else "")
            )
            print(
                f"[ti_llm_benchmark] Found cuDNN at {lib_dir_str}. "
                "Re-starting with updated LD_LIBRARY_PATH...",
                flush=True,
            )
            os.execv(sys.executable, [sys.executable] + sys.argv)
            return


_ensure_cudnn_on_path()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
eval_logger = logging.getLogger("ti_llm_benchmark")


def _limit_type(value: str) -> int | float:
    """Argparse type for --limit: returns int for whole numbers, float for fractions."""
    v = float(value)
    if v <= 0:
        raise argparse.ArgumentTypeError("--limit must be positive")
    return int(v) if v >= 1.0 else v


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark an ONNX LLM using lm-evaluation-harness.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    cfg_grp = parser.add_argument_group("Config")
    cfg_grp.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help="YAML config file (llm_settings.yaml). CLI args override YAML values.",
    )

    model_grp = parser.add_argument_group("Model")
    model_grp.add_argument(
        "--model",
        default=None,
        metavar="PATH",
        help="Path to the .onnx model file.",
    )
    model_grp.add_argument(
        "--tokenizer",
        default=None,
        metavar="ID_OR_PATH",
        help="HuggingFace tokenizer ID or local path. Auto-detected from model dir.",
    )
    model_grp.add_argument(
        "--max_length",
        type=int,
        default=4096,
        metavar="N",
        help="Maximum sequence length in tokens.",
    )
    model_grp.add_argument(
        "--batch_size",
        type=int,
        default=16,
        metavar="N",
        help="(context, continuation) pairs per ORT forward pass.",
    )
    model_grp.add_argument(
        "--max_gen_toks",
        type=int,
        default=256,
        metavar="N",
        help="Max new tokens for generative tasks (e.g. gsm8k).",
    )
    model_grp.add_argument(
        "--device",
        default="cuda",
        metavar="DEVICE",
        help="Execution device: cuda, cpu, or cuda:N. Ignored when --providers is set.",
    )
    model_grp.add_argument(
        "--providers",
        nargs="+",
        default=None,
        metavar="EP",
        help="ORT execution providers in priority order. "
             "E.g. --providers CUDAExecutionProvider CPUExecutionProvider.",
    )
    model_grp.add_argument(
        "--add_bos_token",
        action="store_true",
        default=None,
        help="Force-prepend BOS token. Default: read from tokenizer config.",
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
             "Auto-detected from the model path's parent directory name.",
    )

    eval_grp = parser.add_argument_group("Evaluation")
    eval_grp.add_argument(
        "--tasks",
        default="mmlu",
        metavar="TASK[,TASK,...]",
        help="Comma-separated task names. "
             "Aliases: ceval → ceval-valid, mmlu_redux → mmlu_redux_generative.",
    )
    eval_grp.add_argument(
        "--num_fewshot",
        type=int,
        default=None,
        metavar="K",
        help="Few-shot examples. None uses each task's default.",
    )
    eval_grp.add_argument(
        "--limit",
        type=_limit_type,
        default=None,
        metavar="N_OR_FRAC",
        help=(
            "Limit samples per task. Integer ≥ 1 = absolute count per task; "
            "float in (0,1) = fraction of each task. "
            "For group tasks like 'mmlu' (57 subtasks) the limit applies per subtask — "
            "use a single subtask (e.g. mmlu_abstract_algebra) for a quick smoke test."
        ),
    )
    eval_grp.add_argument(
        "--bootstrap_iters",
        type=int,
        default=100000,
        metavar="N",
        help="Bootstrap iterations for stderr. Set to 0 to skip.",
    )
    eval_grp.add_argument(
        "--allow_code_eval",
        action="store_true",
        default=False,
        help="Set HF_ALLOW_CODE_EVAL=1 for humaneval/mbpp tasks.",
    )

    out_grp = parser.add_argument_group("Output")
    out_grp.add_argument(
        "--output_root",
        default="eval_results",
        metavar="DIR",
        help="Root directory for all results.",
    )
    out_grp.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help="Explicit results JSON path (overrides --output_root structured layout).",
    )
    out_grp.add_argument(
        "--log_samples",
        action="store_true",
        default=False,
        help="Include per-sample outputs in the results JSON.",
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
        elif key not in ("type",):
            eval_logger.warning("Unknown config key ignored: %s", key)
    return args


def _print_results_table(results: dict) -> None:
    task_results = results.get("results", {})
    if not task_results:
        print("No results found.")
        return
    task_col = max(len("Task"), max(len(t) for t in task_results))
    metric_col = 40
    header = f"{'Task':<{task_col}}  {'Metric':<{metric_col}}  Value"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))
    for task_name, metrics in sorted(task_results.items()):
        first = True
        for metric_name, value in sorted(metrics.items()):
            if metric_name.endswith(",none") or metric_name == "alias":
                continue
            task_label = task_name if first else ""
            first = False
            if isinstance(value, float):
                print(f"{task_label:<{task_col}}  {metric_name:<{metric_col}}  {value:.4f}")
            else:
                print(f"{task_label:<{task_col}}  {metric_name:<{metric_col}}  {value}")
    print("=" * len(header) + "\n")


def main(args: argparse.Namespace | None = None) -> int:
    parser = _build_parser()

    if args is None:
        args = parser.parse_args()

    if args.config:
        args = _apply_config(args, parser)

    logging.getLogger().setLevel(getattr(logging, args.verbosity))

    if not args.model:
        eval_logger.error("--model is required (path to .onnx file).")
        return 1

    model_path = Path(args.model)
    if not model_path.exists():
        eval_logger.error(f"ONNX model not found: {args.model}")
        return 1

    try:
        import lm_eval
    except ImportError:
        eval_logger.error(
            "lm_eval package not found. Install with: pip install lm_eval"
        )
        return 1

    from ti_llm_benchmark.backends.onnx_lm import OnnxLM

    eval_logger.info("Initialising OnnxLM backend...")
    try:
        lm = OnnxLM(
            pretrained=str(model_path),
            tokenizer=args.tokenizer,
            max_length=args.max_length,
            max_gen_toks=args.max_gen_toks,
            batch_size=args.batch_size,
            device=args.device,
            providers=args.providers,
            add_bos_token=args.add_bos_token,
        )
    except Exception as exc:
        eval_logger.error(f"Failed to initialise OnnxLM: {exc}")
        raise

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]

    _TASK_ALIASES = {
        "ceval":      "ceval-valid",
        "mmlu_redux": "mmlu_redux_generative",
    }
    resolved_tasks = []
    for t in task_list:
        canonical = _TASK_ALIASES.get(t, t)
        if canonical != t:
            eval_logger.info("Task alias resolved: '%s' → '%s'", t, canonical)
        resolved_tasks.append(canonical)
    task_list = resolved_tasks

    _CODE_EVAL_TASKS = {"humaneval", "mbpp", "mbpp_plus", "humaneval_plus"}
    needs_code_eval = args.allow_code_eval or any(
        t.lower() in _CODE_EVAL_TASKS or t.lower().startswith("humaneval")
        for t in task_list
    )
    if needs_code_eval and os.environ.get("HF_ALLOW_CODE_EVAL") != "1":
        eval_logger.warning(
            "Setting HF_ALLOW_CODE_EVAL=1 for code-evaluation tasks. "
            "Ensure you are running in a sandboxed environment."
        )
        os.environ["HF_ALLOW_CODE_EVAL"] = "1"

    eval_logger.info(
        f"Starting evaluation | tasks={task_list} "
        f"num_fewshot={args.num_fewshot} limit={args.limit}"
    )

    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=task_list,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        bootstrap_iters=args.bootstrap_iters,
        log_samples=args.log_samples,
        confirm_run_unsafe_code=needs_code_eval,
    )

    if results is None:
        eval_logger.warning("simple_evaluate returned None (non-rank-0 process?)")
        return 0

    _print_results_table(results)

    from ti_benchmark_common.path_utils import resolve_model_family, resolve_variant, make_run_dir

    now_iso = datetime.datetime.utcnow().isoformat() + "Z"

    if args.output:
        output_path = Path(args.output)
        run_dir = output_path.parent
    else:
        model_dir = model_path.resolve().parent
        family    = resolve_model_family(model_dir, args.model_name)
        variant   = resolve_variant(model_dir, args.variant)
        task_slug = args.tasks.replace(",", "_")[:60]
        base_dir  = Path(args.output_root) / "llm" / family / "onnx" / variant / task_slug
        run_dir   = make_run_dir(base_dir)
        shot_suffix = (
            f"{args.num_fewshot}shot" if args.num_fewshot is not None else "default_shot"
        )
        output_path = run_dir / f"results_{shot_suffix}.json"

    run_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    eval_logger.info(f"Results saved to: {output_path.resolve()}")

    run_config = {
        "model": str(model_path.resolve()),
        "model_family": family if not args.output else None,
        "variant": variant if not args.output else None,
        "backend": "onnx",
        "tasks": args.tasks,
        "num_fewshot": args.num_fewshot,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "max_gen_toks": args.max_gen_toks,
        "device": args.device,
        "providers": args.providers,
        "bootstrap_iters": args.bootstrap_iters,
        "log_samples": args.log_samples,
        "timestamp_utc": now_iso,
    }
    config_path = run_dir / "run_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)
    eval_logger.info(f"Run config saved to: {config_path.resolve()}")

    print("\n=== Metric Summary ===")
    task_results = results.get("results", {})
    for task_name, metrics in sorted(task_results.items()):
        acc = metrics.get("acc,none") or metrics.get("acc_norm,none") or metrics.get("acc")
        stderr = metrics.get("acc_stderr,none") or metrics.get("acc_norm_stderr,none") or ""
        if acc is not None:
            stderr_str = f" ± {stderr:.4f}" if isinstance(stderr, float) else ""
            print(f"  {task_name:<50}  acc = {acc:.4f}{stderr_str}")
    print(f"\nRun directory : {run_dir.resolve()}")
    print(f"Results JSON  : {output_path.resolve()}")
    print(f"Run config    : {config_path.resolve()}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
