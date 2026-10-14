#!/usr/bin/env python3
"""
HuggingFace backend wrapper for lmms-eval with structured output directory.

Mirrors the structured output convention of ``ti_vlm_benchmark/run_eval.py``
so that ``generate_report.py`` can auto-discover and compare both backends.

Output path: ``{output_root}/vlm/{model_family}/hf/{task}/run_{timestamp}/``

Model family is auto-detected from ``pretrained=`` in ``--model_args``
(basename of Hub ID or local path). Override with ``--model_name``.

Usage
-----
# Auto-detected model_name ("Qwen3-VL-2B-Instruct"):
    python ti_vlm_benchmark/run_hf_eval.py \\
        --model qwen3_vl \\
        --model_args "pretrained=Qwen/Qwen3-VL-2B-Instruct" \\
        --tasks mme --batch_size 1 --log_samples

# Explicit model_name override:
    python ti_vlm_benchmark/run_hf_eval.py \\
        --model qwen3_vl \\
        --model_args "pretrained=/local/models/Qwen3-VL-2B-Instruct" \\
        --tasks mme --model_name Qwen3-VL-2B-Instruct \\
        --batch_size 1 --log_samples

All standard lmms-eval CLI arguments are supported.
"""

import argparse
import sys
import json
from datetime import datetime
from pathlib import Path


def _resolve_model_family_from_model_args(model_args: str, explicit: str | None = None) -> str | None:
    """Extract model family from pretrained= in --model_args string."""
    if explicit:
        return explicit
    for part in model_args.split(","):
        if part.strip().startswith("pretrained="):
            val = part.strip()[len("pretrained="):]
            return Path(val).name or val.split("/")[-1]
    return None


def _build_structured_output_path(
    output_root: str,
    model_name: str,
    tasks: str,
    timestamp: str,
) -> str:
    """Build a structured output path for the HF VLM backend.

    Path format: ``{output_root}/vlm/{model_name}/hf/{task}/run_{timestamp}/``
    """
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    task_dir = task_list[0] if len(task_list) == 1 else "multi_task"
    path = Path(output_root) / "vlm" / model_name / "hf" / task_dir / f"run_{timestamp}"
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def _log_exact_matches(output_dir: str):
    """Parse the generated lmms-eval samples JSONL and log exact matches."""
    output_path = Path(output_dir)
    # Use rglob to search recursively through any subdirectories, 
    # and match broader naming conventions (e.g., mme_samples.jsonl, samples.json)
    sample_files = list(output_path.rglob("*sample*.json*"))

    if not sample_files:
        print(f"[run_hf_eval] No sample log files found anywhere in: {output_path}")
        print("[run_hf_eval] Ensure '--log_samples' was passed and the run completed successfully.")
        return

    for sample_file in sample_files:
        exact_match_count = 0
        total_samples = 0
        
        try:
            with open(sample_file, 'r', encoding='utf-8') as f:
                # lmms-eval sample logs are typically JSONL (one JSON object per line)
                for line in f:
                    if not line.strip():
                        continue
                        
                    data = json.loads(line)
                    total_samples += 1
                    
                    # Extract target and response
                    raw_target = str(data.get("target", ""))
                    # Extract the model's response based on the structure in image.png
                    if "filtered_resps" in data:
                        # For tasks like MME where the response is already parsed into a string
                        raw_answer = str(data["filtered_resps"])
                    else:
                        # Fallback for raw tasks where it might be a nested list
                        resps = data.get("resps", [])
                        if resps and isinstance(resps[0], list) and len(resps[0]) > 0:
                            raw_answer = str(resps[0][0])
                        elif resps:
                            raw_answer = str(resps[0])
                        else:
                            raw_answer = ""

                    if raw_target:
                        clean_target = raw_target.strip().lower()
                        clean_answer = raw_answer.strip().lower()
                        
                        if clean_answer == clean_target:
                            exact_match_count += 1
                            
            if total_samples > 0:
                print(f"\n[run_hf_eval] Exact Match Summary for {sample_file.name}:")
                print(f" -> {exact_match_count} / {total_samples} ({(exact_match_count/total_samples)*100:.2f}%)\n")
            
        except json.JSONDecodeError:
            print(f"[run_hf_eval] Could not parse {sample_file.name} as JSONL line-by-line. Skipping.")
        except Exception as e:
            print(f"[run_hf_eval] Error reading {sample_file.name}: {e}") 


def main() -> int:
    # Pre-parse only our custom flags; pass everything else to lmms_eval
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--output_root", default="eval_results",
                            help="Root directory for all results (default: eval_results/).")
    pre_parser.add_argument("--model_name", default=None,
                            help="Model family name for directory (auto-detected if omitted).")
    pre_parser.add_argument("--run_name", default=None,
                            help="Alias for --model_name (kept for backward compatibility).")
    our_args, remaining_argv = pre_parser.parse_known_args()

    # Resolve model_name: explicit > --run_name > parse pretrained= from --model_args
    explicit_name = our_args.model_name or our_args.run_name
    model_args_str = None
    for i, arg in enumerate(remaining_argv):
        if arg == "--model_args" and i + 1 < len(remaining_argv):
            model_args_str = remaining_argv[i + 1]
            break
        if arg.startswith("--model_args="):
            model_args_str = arg.split("=", 1)[1]
            break
    model_name = (
        _resolve_model_family_from_model_args(model_args_str, explicit_name)
        if model_args_str
        else explicit_name
    ) or "unknown_model"

    # Track if output_path and log_samples are present
    has_output_path = False
    output_path = None
    has_log_samples = "--log_samples" in remaining_argv

    for i, arg in enumerate(remaining_argv):
        if arg == "--output_path" and i + 1 < len(remaining_argv):
            has_output_path = True
            output_path = remaining_argv[i + 1]
        elif arg.startswith("--output_path="):
            has_output_path = True
            output_path = arg.split("=", 1)[1]

    if not has_output_path:
        tasks = None
        for i, arg in enumerate(remaining_argv):
            if arg == "--tasks" and i + 1 < len(remaining_argv):
                tasks = remaining_argv[i + 1]
                break
            if arg.startswith("--tasks="):
                tasks = arg.split("=", 1)[1]
                break

        if tasks:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = _build_structured_output_path(
                our_args.output_root, model_name, tasks, timestamp
            )
            remaining_argv.extend(["--output_path", output_path])
            print(f"[run_hf_eval] Output path: {output_path}", flush=True)
        else:
            print("[run_hf_eval] WARNING: --tasks not found; cannot compute output path.",
                  flush=True)

    # Delegate to lmms_eval's unified CLI dispatcher
    sys.argv = [sys.argv[0]] + remaining_argv
    from lmms_eval.cli.dispatch import main as lmms_main
    exit_code = lmms_main() or 0

    # --- NEW: Run exact match logger if generation succeeded and logs were saved ---
    if exit_code == 0 and has_log_samples and output_path:
        _log_exact_matches(output_path)

    return exit_code


if __name__ == "__main__":
    # Ensure repo root is on sys.path
    _repo_root = Path(__file__).resolve().parent.parent
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

    sys.exit(main())
