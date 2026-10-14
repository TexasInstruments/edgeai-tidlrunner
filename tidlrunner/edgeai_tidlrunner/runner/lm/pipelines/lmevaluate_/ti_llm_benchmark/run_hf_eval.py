#!/usr/bin/env python3
"""
run_hf_eval.py — Evaluate a HuggingFace model using the native lm-eval HF backend.

.. note::
    The lm-evaluation-harness already ships a built-in CLI that can run HF models
    directly without this wrapper::

        # Equivalent native command (no structured output layout):
        lm-eval run \\
            --model hf \\
            --model_args pretrained=/path/to/Llama-3.2-1B-Instruct,dtype=float16 \\
            --tasks mmlu \\
            --num_fewshot 5 \\
            --output_path ./results_raw/

    This script is a **thin wrapper** around the same ``lm_eval.simple_evaluate()``
    call that the built-in CLI uses internally.  Its only additional value is:

    1. Saving results in the **same structured directory layout** as ``run_eval.py``
       (ONNX backend) so ``generate_report.py`` can consolidate both automatically.
    2. Deriving a consistent ``<ModelName>_hf_<dtype>`` directory name so the HF row
       appears alongside ONNX fp16/int8 rows in the pivot CSV with the same
       ``model_family``, and the dtype is encoded in the directory name for comparison.

Produces results in the **same directory structure** as ``run_eval.py`` (ONNX backend)
so that ``ti_llm_benchmark/compare/generate_report.py`` can consolidate both into a single pivot CSV
for direct ONNX vs HF comparison.

Output layout::

    results/
      <task_slug>/
        <model_name>_hf/          ← e.g. "Llama-3.2-1B-Instruct_hf"
          run_YYYYMMDD_HHMMSS/
            results_5shot.json    ← full lm-eval results dict
            run_config.json       ← backend=hf, model, dtype, tasks, timestamp

The ``_hf`` suffix acts as the precision token so ``generate_report.py`` parses:
    model_family = "Llama-3.2-1B-Instruct"
    precision    = "hf"

This makes the HF row appear alongside ONNX fp16/int8 rows in the pivot CSV.

Model path examples
-------------------
    Local directory (dtype=float16):
        /path/to/huggingface/Llama/Llama-3.2-1B-Instruct
        → model_name = "Llama-3.2-1B-Instruct_hf_fp16"

    HuggingFace Hub ID (dtype=auto):
        meta-llama/Llama-3.2-1B-Instruct
        → model_name = "Llama-3.2-1B-Instruct_hf_auto"

    Local directory (dtype=int4 / quantized HF model):
        /path/to/Llama-3.2-1B-Instruct-int4
        → model_name = "Llama-3.2-1B-Instruct-int4_hf_int4"

Usage
-----
    # Basic MMLU evaluation
    python ti_llm_benchmark/run_hf_eval.py \\
        --model  /path/to/huggingface/Llama/Llama-3.2-1B-Instruct \\
        --tasks  mmlu \\
        --num_fewshot 5

    # Multi-task, fp16, custom output dir
    python ti_llm_benchmark/run_hf_eval.py \\
        --model  /path/to/Llama-3.2-1B-Instruct \\
        --tasks  mmlu,arc_challenge,hellaswag \\
        --dtype  float16 \\
        --batch_size 8 \\
        --output_root /mnt/eval_results

    # HuggingFace Hub model
    python ti_llm_benchmark/run_hf_eval.py \\
        --model  meta-llama/Llama-3.2-1B-Instruct \\
        --tasks  mmlu \\
        --dtype  bfloat16

    # Quick smoke test
    python ti_llm_benchmark/run_hf_eval.py \\
        --model  /path/to/Llama-3.2-1B-Instruct \\
        --tasks  mmlu_abstract_algebra \\
        --limit  10
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure the repo root is on sys.path so that ti_llm_benchmark is importable
# when this script is run directly.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
eval_logger = logging.getLogger("ti_llm_benchmark.hf_baseline")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _limit_type(value: str) -> int | float:
    """Argparse type for --limit: returns int for whole numbers, float for fractions."""
    v = float(value)
    if v <= 0:
        raise argparse.ArgumentTypeError("--limit must be positive")
    return int(v) if v >= 1.0 else v


def _resolve_model_family(model: str, explicit: str | None = None) -> str:
    """Resolve model family name: explicit flag > config file > path basename.

    For local paths, reads ``_name_or_path`` from ``config.json`` or
    ``tokenizer_config.json``.  For Hub IDs (``org/ModelName``), uses the
    last path component directly.
    """
    if explicit:
        return explicit
    model_dir = Path(model)
    if model_dir.exists():
        for cfg in ("config.json", "tokenizer_config.json"):
            p = model_dir / cfg
            if p.exists():
                try:
                    with open(p) as f:
                        data = json.load(f)
                    name = data.get("_name_or_path") or data.get("name_or_path", "")
                    if name:
                        return Path(name).name
                except Exception:
                    pass
    return Path(model).name or model.split("/")[-1]


def _make_run_dir(base_dir: Path) -> Path:
    """Return a timestamped run directory path under *base_dir* (not created yet)."""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return base_dir / f"run_{ts}"


def print_results_table(results: dict) -> None:
    """Print a human-readable results table to stdout (mirrors run_eval.py)."""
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
                print(
                    f"{task_label:<{task_col}}  "
                    f"{metric_name:<{metric_col}}  "
                    f"{value:.4f}"
                )
            else:
                print(
                    f"{task_label:<{task_col}}  "
                    f"{metric_name:<{metric_col}}  "
                    f"{value}"
                )

    print("=" * len(header) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a HuggingFace model using the native lm-eval HF backend.\n\n"
            "Results are saved in the same directory structure as run_eval.py so\n"
            "generate_report.py can consolidate ONNX and HF results into one CSV."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Model ──────────────────────────────────────────────────────────────
    model_grp = parser.add_argument_group("Model")
    model_grp.add_argument(
        "--model",
        required=True,
        metavar="ID_OR_PATH",
        help=(
            "HuggingFace Hub model ID (e.g. 'meta-llama/Llama-3.2-1B-Instruct') "
            "or local path to a model directory."
        ),
    )
    model_grp.add_argument(
        "--dtype",
        default="auto",
        metavar="DTYPE",
        help=(
            "Model weight dtype. Accepted values: 'auto', 'float16', 'bfloat16', "
            "'float32'. 'auto' lets transformers choose based on the model config. "
            "Use 'float16' for a fair comparison with an ONNX fp16 model. "
            "[default: auto]"
        ),
    )
    model_grp.add_argument(
        "--device",
        default="cuda",
        metavar="DEVICE",
        help=(
            "Execution device: 'cuda' (default), 'cpu', or 'cuda:N' for a "
            "specific GPU index. [default: cuda]"
        ),
    )
    model_grp.add_argument(
        "--batch_size",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Batch size for the HF backend. The HF backend supports auto-batching "
            "— pass 'auto' via --batch_size_str if you want that. [default: 1]"
        ),
    )
    model_grp.add_argument(
        "--max_length",
        type=int,
        default=4096,
        metavar="N",
        help="Override the model's maximum sequence length in tokens.",
    )
    model_grp.add_argument(
        "--trust_remote_code",
        action="store_true",
        default=False,
        help="Pass trust_remote_code=True to transformers (required for some models).",
    )
    model_grp.add_argument(
        "--add_bos_token",
        action="store_true",
        default=None,
        help="Force-prepend BOS token to every input.",
    )
    model_grp.add_argument(
        "--revision",
        default=None,
        metavar="REV",
        help="HuggingFace Hub revision (branch, tag, or commit hash). [default: main]",
    )
    model_grp.add_argument(
        "--model_name",
        default=None,
        metavar="NAME",
        help="Override the model family name used in the output directory. "
             "Auto-detected from config.json/_name_or_path when not set.",
    )

    # ── Evaluation ─────────────────────────────────────────────────────────
    eval_grp = parser.add_argument_group("Evaluation")
    eval_grp.add_argument(
        "--tasks",
        default="mmlu",
        metavar="TASK[,TASK,...]",
        help=(
            "Comma-separated list of task names. "
            "Use 'mmlu' for all MMLU subtasks, or e.g. "
            "'mmlu_abstract_algebra,arc_easy,hellaswag'. [default: mmlu]"
        ),
    )
    eval_grp.add_argument(
        "--num_fewshot",
        type=int,
        default=None,
        metavar="K",
        help="Number of few-shot examples. None uses each task's default.",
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
        help="Number of bootstrap iterations for stderr estimation. [default: 100000]",
    )
    eval_grp.add_argument(
        "--log_samples",
        action="store_true",
        default=False,
        help="Include per-sample model outputs in the results JSON.",
    )

    # ── Output ─────────────────────────────────────────────────────────────
    out_grp = parser.add_argument_group("Output")
    out_grp.add_argument(
        "--output_root",
        default="eval_results",
        metavar="DIR",
        help=(
            "Root directory for all results. "
            "Output path: <output_root>/llm/<model_name>/hf/<dtype>/<task>/run_ts/. "
            "[default: eval_results]"
        ),
    )
    out_grp.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help=(
            "Explicit path to save results JSON (overrides --output_root "
            "and the structured directory layout)."
        ),
    )
    out_grp.add_argument(
        "--verbosity",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity level. [default: INFO]",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    logging.getLogger().setLevel(getattr(logging, args.verbosity))

    # ------------------------------------------------------------------ #
    # Import lm_eval
    # ------------------------------------------------------------------ #
    try:
        import lm_eval
    except ImportError:
        eval_logger.error(
            "lm_eval package not found. "
            "Install it with:  pip install lm_eval  "
            "or  pip install -e /path/to/lm-evaluation-harness"
        )
        return 1

    # ------------------------------------------------------------------ #
    # Build model_args string for the HF backend
    # ------------------------------------------------------------------ #
    model_args_parts = [f"pretrained={args.model}"]
    model_args_parts.append(f"dtype={args.dtype}")
    model_args_parts.append(f"device={args.device}")

    if args.batch_size != 1:
        model_args_parts.append(f"batch_size={args.batch_size}")

    if args.max_length is not None:
        model_args_parts.append(f"max_length={args.max_length}")

    if args.trust_remote_code:
        model_args_parts.append("trust_remote_code=True")

    if args.add_bos_token is not None:
        model_args_parts.append(f"add_bos_token={args.add_bos_token}")

    if args.revision is not None:
        model_args_parts.append(f"revision={args.revision}")

    model_args_str = ",".join(model_args_parts)

    eval_logger.info(f"HF backend model_args: {model_args_str}")

    # ------------------------------------------------------------------ #
    # Build task list
    # ------------------------------------------------------------------ #
    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]

    eval_logger.info(
        f"Starting HF evaluation | model={args.model} "
        f"tasks={task_list} num_fewshot={args.num_fewshot} "
        f"limit={args.limit} dtype={args.dtype}"
    )

    # ------------------------------------------------------------------ #
    # Run evaluation via the native HF backend
    # ------------------------------------------------------------------ #
    results = lm_eval.simple_evaluate(
        model="hf",
        model_args=model_args_str,
        tasks=task_list,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        bootstrap_iters=args.bootstrap_iters,
        log_samples=args.log_samples,
    )

    if results is None:
        eval_logger.warning("simple_evaluate returned None (non-rank-0 process?)")
        return 0

    # ------------------------------------------------------------------ #
    # Display results table to stdout
    # ------------------------------------------------------------------ #
    print_results_table(results)

    # ------------------------------------------------------------------ #
    # Determine output directory / file paths
    # ------------------------------------------------------------------ #
    now_iso = datetime.datetime.utcnow().isoformat() + "Z"

    if args.output:
        # Explicit override: user specified a full file path
        output_path = Path(args.output)
        run_dir = output_path.parent
    else:
        # Unified layout:
        #   <output_root>/llm/<family>/hf/<dtype>/<task>/run_YYYYMMDD_HHMMSS/
        family    = _resolve_model_family(args.model, args.model_name)
        task_slug = args.tasks.replace(",", "_")[:60]
        base_dir  = Path(args.output_root) / "llm" / family / "hf" / args.dtype / task_slug
        run_dir   = _make_run_dir(base_dir)
        shot_suffix = (
            f"{args.num_fewshot}shot"
            if args.num_fewshot is not None
            else "default_shot"
        )
        output_path = run_dir / f"results_{shot_suffix}.json"

    run_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Save results JSON
    # ------------------------------------------------------------------ #
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    eval_logger.info(f"Results saved to: {output_path.resolve()}")

    # ------------------------------------------------------------------ #
    # Save run_config.json (metadata alongside results)
    # ------------------------------------------------------------------ #
    run_config = {
        "backend":        "hf",
        "model":          args.model,
        "model_family":   family if not args.output else None,
        "dtype":          args.dtype,
        "device":         args.device,
        "tasks":          args.tasks,
        "num_fewshot":    args.num_fewshot,
        "limit":          args.limit,
        "batch_size":     args.batch_size,
        "max_length":     args.max_length,
        "trust_remote_code": args.trust_remote_code,
        "add_bos_token":  args.add_bos_token,
        "revision":       args.revision,
        "bootstrap_iters": args.bootstrap_iters,
        "log_samples":    args.log_samples,
        "timestamp_utc":  now_iso,
    }
    config_path = run_dir / "run_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)
    eval_logger.info(f"Run config saved to: {config_path.resolve()}")

    # ------------------------------------------------------------------ #
    # Print compact metric summary to stdout
    # ------------------------------------------------------------------ #
    print("\n=== Metric Summary (HF baseline) ===")
    task_results = results.get("results", {})
    for task_name, metrics in sorted(task_results.items()):
        acc = (
            metrics.get("acc,none")
            or metrics.get("acc_norm,none")
            or metrics.get("acc")
        )
        stderr = (
            metrics.get("acc_stderr,none")
            or metrics.get("acc_norm_stderr,none")
            or ""
        )
        if acc is not None:
            stderr_str = f" ± {stderr:.4f}" if isinstance(stderr, float) else ""
            print(f"  {task_name:<50}  acc = {acc:.4f}{stderr_str}")

    print(f"\nModel         : {args.model}")
    print(f"dtype         : {args.dtype}")
    print(f"Run directory : {run_dir.resolve()}")
    print(f"Results JSON  : {output_path.resolve()}")
    print(f"Run config    : {config_path.resolve()}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
