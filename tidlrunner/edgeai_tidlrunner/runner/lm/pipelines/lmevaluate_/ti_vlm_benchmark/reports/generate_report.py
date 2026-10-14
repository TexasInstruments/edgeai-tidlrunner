#!/usr/bin/env python3
"""
Comparison report generator for ONNX vs HuggingFace backend evaluation results.

Reads lmms-eval output files from a structured directory tree and produces:
  1. ``comparison_summary.csv``  — accuracy metric scores side-by-side per task
  2. ``comparison_samples.csv``  — per-sample responses and correctness flags

Expected directory structure (written by run_eval.py and python -m lmms_eval):

    eval_results/
    ├── onnx/
    │   └── {run_name}/
    │       └── {task}/
    │           └── {timestamp}/
    │               ├── *_results.json
    │               └── *_samples_{task}.jsonl
    └── hf/
        └── {run_name}/
            └── {task}/
                └── {timestamp}/
                    ├── *_results.json
                    └── *_samples_{task}.jsonl

Usage
-----
# Auto-discover latest runs for a given run_name + task:
    python ti_vlm_benchmark/compare/generate_report.py \\
        --run_name Qwen3_VL_2B \\
        --tasks mme \\
        --output_root eval_results/ \\
        --output_dir eval_results/reports/vlm/Qwen3_VL_2B_mme/

# Explicit result files:
    python ti_vlm_benchmark/compare/generate_report.py \\
        --onnx_results eval_results/onnx/Qwen3_VL_2B/mme/20260716_172600/results.json \\
        --hf_results   eval_results/hf/Qwen3_VL_2B/mme/20260716_173000/results.json \\
        --output_dir   eval_results/reports/vlm/

# List all available runs:
    python ti_vlm_benchmark/compare/generate_report.py --list --output_root eval_results/
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Discovery helpers
# ---------------------------------------------------------------------------

def _find_latest_run_dir(backend_root: Path) -> Optional[Path]:
    """Return the most recent timestamp sub-directory under backend_root."""
    if not backend_root.is_dir():
        return None
    candidates = sorted(
        [d for d in backend_root.iterdir() if d.is_dir()],
        key=lambda d: d.name,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _find_results_json(run_dir: Path) -> Optional[Path]:
    """Find the *_results.json file inside a run directory.

    Searches recursively to handle lmms_eval's extra model-name subdirectory:
      {timestamp}/                          ← ONNX (flat)
          20260716_200313_results.json
      {timestamp}/Qwen__Qwen3-VL-2B/       ← HF (one extra level)
          20260716_203024_results.json
    """
    # Try flat first (ONNX layout)
    matches = list(run_dir.glob("*_results.json"))
    if not matches:
        # Try one level deeper (HF layout: timestamp/model_name/results.json)
        matches = list(run_dir.glob("*/*_results.json"))
    if not matches:
        # Plain results.json fallback
        plain = run_dir / "results.json"
        if plain.exists():
            return plain
        for p in run_dir.glob("*/results.json"):
            return p
        return None
    return sorted(matches)[-1]


def _find_samples_jsonl(run_dir: Path, task: str) -> Optional[Path]:
    """Find the *_samples_{task}.jsonl file inside a run directory.

    Searches recursively to handle lmms_eval's extra model-name subdirectory.
    """
    # Try flat first (ONNX layout)
    matches = list(run_dir.glob(f"*_samples_{task}.jsonl"))
    if not matches:
        matches = list(run_dir.glob("*_samples_*.jsonl"))
    if not matches:
        # Try one level deeper (HF layout)
        matches = list(run_dir.glob(f"*/*_samples_{task}.jsonl"))
    if not matches:
        matches = list(run_dir.glob("*/*_samples_*.jsonl"))
    if not matches:
        matches = list(run_dir.glob("**/*samples*.jsonl"))
    return sorted(matches)[-1] if matches else None


def discover_run(
    output_root: Path,
    backend: str,
    run_name: str,
    task: str,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Discover the latest results.json and samples.jsonl for a backend run."""
    backend_root = output_root / backend / run_name / task
    run_dir = _find_latest_run_dir(backend_root)
    if run_dir is None:
        return None, None
    results = _find_results_json(run_dir)
    samples = _find_samples_jsonl(run_dir, task)
    return results, samples


def _extract_run_ts(results_path: Path) -> str:
    """Extract the run timestamp from a results file path.

    Walks up the path parts looking for a directory named ``YYYYMMDD_HHMMSS``.
    This handles both flat layout (ONNX) and nested layout (HF adds a model
    subdir between the timestamp dir and the results file):

      onnx/.../20260716_173310/20260716_200313_results.json  → 20260716_173310
      hf/.../20260716_180020/Qwen__Model/20260716_203024_results.json → 20260716_180020
    """
    import re
    _TS_RE = re.compile(r"^\d{8}_\d{6}$")
    for part in reversed(results_path.parts):
        if _TS_RE.match(part):
            return part
    # Fallback: use immediate parent name
    return results_path.parent.name


def list_available_runs(output_root: Path) -> None:
    """Print all available runs in the structured output tree."""
    print(f"\nAvailable runs under: {output_root}\n")
    for backend_dir in sorted(output_root.iterdir()):
        if not backend_dir.is_dir():
            continue
        backend = backend_dir.name
        for run_name_dir in sorted(backend_dir.iterdir()):
            if not run_name_dir.is_dir():
                continue
            run_name = run_name_dir.name
            for task_dir in sorted(run_name_dir.iterdir()):
                if not task_dir.is_dir():
                    continue
                task = task_dir.name
                for ts_dir in sorted(task_dir.iterdir(), reverse=True):
                    if not ts_dir.is_dir():
                        continue
                    results = _find_results_json(ts_dir)
                    samples = _find_samples_jsonl(ts_dir, task)
                    status = "✓" if results else "✗"
                    print(
                        f"  {status} {backend:6s} | {run_name:20s} | {task:20s} | "
                        f"{ts_dir.name}  "
                        f"[results={'yes' if results else 'no'}, "
                        f"samples={'yes' if samples else 'no'}]"
                    )


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_results_json(path: Path) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def load_samples_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Throughput helpers
# ---------------------------------------------------------------------------

def _extract_tokens_per_sec(results_data: Dict[str, Any]) -> Optional[float]:
    """Extract tokens/sec from a results JSON.

    lmms-eval writes throughput under ``results_data["throughput"]["avg_speed"]``
    (populated by ``log_metrics()`` in model wrappers).  Returns None if absent.
    """
    throughput = results_data.get("throughput", {})
    val = throughput.get("avg_speed")
    if val is not None:
        try:
            return float(val)
        except (TypeError, ValueError):
            pass
    return None


# ---------------------------------------------------------------------------
# Summary CSV — only primary accuracy metrics
# ---------------------------------------------------------------------------

def _get_primary_metrics(results_data: Dict[str, Any], task: str) -> List[str]:
    """Return the list of primary accuracy metric names for a task.

    Uses the ``higher_is_better`` section of the results JSON, which
    lmms-eval populates with exactly the metrics that matter (no stderr,
    no CLT, no metadata).  Falls back to filtering result keys if absent.
    """
    hib = results_data.get("higher_is_better", {}).get(task, {})
    if hib:
        return sorted(hib.keys())

    # Fallback: filter result keys to remove known non-metric suffixes
    task_results = results_data.get("results", {}).get(task, {})
    exclude_suffixes = (
        "_stderr", "_stderr_clt", "_stderr_clustered",
    )
    metrics = []
    for key in task_results:
        bare = key.removesuffix(",none")
        if bare == "alias":
            continue
        if any(bare.endswith(s) for s in exclude_suffixes):
            continue
        metrics.append(bare)
    return sorted(set(metrics))


def build_summary_rows(
    run_name: str,
    task: str,
    onnx_results: Dict[str, Any],
    hf_results: Dict[str, Any],
    onnx_ts: str,
    hf_ts: str,
) -> List[Dict[str, Any]]:
    """Build rows for comparison_summary.csv.

    Only primary accuracy/score metrics are included.  The authoritative
    list comes from ``higher_is_better`` in the results JSON, which
    lmms-eval populates with exactly the metrics that matter.

    Also includes ``onnx_tokens_per_sec`` and ``hf_tokens_per_sec`` from
    the ``throughput.avg_speed`` field written by ``log_metrics()``.
    """
    rows = []

    onnx_task = onnx_results.get("results", {}).get(task, {})
    hf_task = hf_results.get("results", {}).get(task, {})

    # Extract throughput (tokens/sec) — one value per run, not per metric
    onnx_tps = _extract_tokens_per_sec(onnx_results)
    hf_tps = _extract_tokens_per_sec(hf_results)
    onnx_tps_str = f"{onnx_tps:.4f}" if onnx_tps is not None else "N/A"
    hf_tps_str = f"{hf_tps:.4f}" if hf_tps is not None else "N/A"

    # Union of primary metrics from both backends
    onnx_metrics = set(_get_primary_metrics(onnx_results, task))
    hf_metrics = set(_get_primary_metrics(hf_results, task))
    primary_metrics = sorted(onnx_metrics | hf_metrics)

    for metric_name in primary_metrics:
        # lmms-eval stores values under "metric_name,none"
        key = f"{metric_name},none"
        onnx_val = onnx_task.get(key, onnx_task.get(metric_name))
        hf_val = hf_task.get(key, hf_task.get(metric_name))

        try:
            delta = float(onnx_val) - float(hf_val)
            delta_pct = (delta / float(hf_val) * 100) if float(hf_val) != 0 else None
            delta_str = f"{delta:+.4f}"
            delta_pct_str = f"{delta_pct:+.2f}%" if delta_pct is not None else "N/A"
        except (TypeError, ValueError):
            delta_str = "N/A"
            delta_pct_str = "N/A"

        rows.append({
            "run_name": run_name,
            "task": task,
            "metric": metric_name,
            "onnx_score": onnx_val,
            "hf_score": hf_val,
            "delta": delta_str,
            "delta_pct": delta_pct_str,
            "onnx_tokens_per_sec": onnx_tps_str,
            "hf_tokens_per_sec": hf_tps_str,
            "onnx_run_ts": onnx_ts,
            "hf_run_ts": hf_ts,
        })

    return rows


def write_summary_csv(rows: List[Dict[str, Any]], output_path: Path) -> None:
    if not rows:
        print("  [summary] No metric rows to write.")
        return
    fieldnames = ["run_name", "task", "metric", "onnx_score", "hf_score",
                  "delta", "delta_pct",
                  "onnx_tokens_per_sec", "hf_tokens_per_sec",
                  "onnx_run_ts", "hf_run_ts"]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [summary] Written: {output_path}  ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Per-sample CSV
# ---------------------------------------------------------------------------

def _extract_response(sample: Dict[str, Any]) -> str:
    """Extract the model's text response from a sample dict."""
    resp = sample.get("filtered_resps")
    if resp is None:
        resp = sample.get("resps")
    if isinstance(resp, list):
        resp = resp[0] if resp else ""
    if isinstance(resp, list):
        resp = resp[0] if resp else ""
    return str(resp) if resp is not None else ""


def _extract_correctness(sample: Dict[str, Any]) -> Optional[float]:
    """Extract a correctness score (0/1) from a sample dict."""
    for key, val in sample.items():
        if isinstance(val, dict) and "score" in val:
            try:
                return float(val["score"])
            except (TypeError, ValueError):
                pass
    return None


def _extract_category(sample: Dict[str, Any]) -> str:
    """Extract category from input_media path or other fields."""
    media = sample.get("input_media", [])
    if media and isinstance(media, list):
        first = str(media[0])
        parts = first.split("/")
        if len(parts) > 1:
            return parts[0]
    return sample.get("category", "")


def build_sample_rows(
    onnx_samples: List[Dict[str, Any]],
    hf_samples: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Join ONNX and HF samples on doc_id and build comparison rows."""
    hf_by_id: Dict[int, Dict[str, Any]] = {s["doc_id"]: s for s in hf_samples}
    onnx_by_id: Dict[int, Dict[str, Any]] = {s["doc_id"]: s for s in onnx_samples}

    all_ids = sorted(set(onnx_by_id.keys()) | set(hf_by_id.keys()))
    rows = []

    for doc_id in all_ids:
        onnx_s = onnx_by_id.get(doc_id, {})
        hf_s = hf_by_id.get(doc_id, {})
        ref = onnx_s if onnx_s else hf_s

        onnx_resp = _extract_response(onnx_s) if onnx_s else ""
        hf_resp = _extract_response(hf_s) if hf_s else ""
        onnx_correct = _extract_correctness(onnx_s) if onnx_s else None
        hf_correct = _extract_correctness(hf_s) if hf_s else None

        if onnx_correct is not None and hf_correct is not None:
            if onnx_correct == hf_correct:
                agreement = "agree_correct" if onnx_correct > 0 else "agree_wrong"
            else:
                agreement = "disagree"
        else:
            agreement = "unknown"

        rows.append({
            "doc_id": doc_id,
            "category": _extract_category(ref),
            "question": ref.get("input", ""),
            "target": ref.get("target", ""),
            "onnx_response": onnx_resp,
            "hf_response": hf_resp,
            "onnx_correct": onnx_correct if onnx_correct is not None else "",
            "hf_correct": hf_correct if hf_correct is not None else "",
            "agreement": agreement,
        })

    return rows


def write_samples_csv(rows: List[Dict[str, Any]], output_path: Path) -> None:
    if not rows:
        print("  [samples] No sample rows to write.")
        return
    fieldnames = ["doc_id", "category", "question", "target",
                  "onnx_response", "hf_response",
                  "onnx_correct", "hf_correct", "agreement"]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [samples] Written: {output_path}  ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate ONNX vs HF comparison CSV reports from lmms-eval results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Discovery mode
    parser.add_argument("--run_name", help="Model label (e.g. Qwen3_VL_2B).")
    parser.add_argument("--tasks", help="Comma-separated task name(s) (e.g. mme).")
    parser.add_argument(
        "--output_root", default="eval_results/",
        help="Root directory of structured eval results (default: eval_results/).",
    )

    # Explicit mode
    parser.add_argument("--onnx_results", help="Explicit path to ONNX *_results.json.")
    parser.add_argument("--hf_results", help="Explicit path to HF *_results.json.")
    parser.add_argument("--onnx_samples", help="Explicit path to ONNX *_samples_*.jsonl.")
    parser.add_argument("--hf_samples", help="Explicit path to HF *_samples_*.jsonl.")

    # Output
    parser.add_argument(
        "--output_dir", default=None,
        help="Directory to write CSV reports. Defaults to output_root/reports/{run_name}_{task}/.",
    )

    # Utility
    parser.add_argument("--list", action="store_true",
                        help="List all available runs in output_root and exit.")

    args = parser.parse_args()
    output_root = Path(args.output_root)

    # ── List mode ─────────────────────────────────────────────────────────────
    if args.list:
        if not output_root.exists():
            print(f"output_root does not exist: {output_root}")
            return 1
        list_available_runs(output_root)
        return 0

    # ── Resolve result file paths ─────────────────────────────────────────────
    task_list = [t.strip() for t in (args.tasks or "").split(",") if t.strip()]

    if args.onnx_results and args.hf_results:
        # Explicit mode
        onnx_results_path = Path(args.onnx_results)
        hf_results_path = Path(args.hf_results)
        onnx_samples_path = Path(args.onnx_samples) if args.onnx_samples else None
        hf_samples_path = Path(args.hf_samples) if args.hf_samples else None

        if not task_list:
            data = load_results_json(onnx_results_path)
            task_list = list(data.get("results", {}).keys())

        onnx_ts = _extract_run_ts(onnx_results_path)
        hf_ts = _extract_run_ts(hf_results_path)
        run_name = args.run_name or "unknown"

        if onnx_samples_path is None:
            for task in task_list:
                onnx_samples_path = _find_samples_jsonl(onnx_results_path.parent, task)
                if onnx_samples_path:
                    break
        if hf_samples_path is None:
            for task in task_list:
                hf_samples_path = _find_samples_jsonl(hf_results_path.parent, task)
                if hf_samples_path:
                    break

    elif args.run_name and task_list:
        # Discovery mode
        run_name = args.run_name
        onnx_results_path = hf_results_path = None
        onnx_samples_path = hf_samples_path = None
        onnx_ts = hf_ts = ""

        for task in task_list:
            o_res, o_samp = discover_run(output_root, "onnx", run_name, task)
            h_res, h_samp = discover_run(output_root, "hf", run_name, task)

            if o_res is None:
                print(f"  [WARN] No ONNX results found for {run_name}/{task}")
            if h_res is None:
                print(f"  [WARN] No HF results found for {run_name}/{task}")

            if o_res:
                onnx_results_path = o_res
                onnx_ts = _extract_run_ts(o_res)
                onnx_samples_path = o_samp
            if h_res:
                hf_results_path = h_res
                hf_ts = _extract_run_ts(h_res)
                hf_samples_path = h_samp

        if onnx_results_path is None or hf_results_path is None:
            print("ERROR: Could not find both ONNX and HF results. "
                  "Use --list to see available runs.")
            return 1
    else:
        parser.print_help()
        print("\nERROR: Provide either (--run_name + --tasks) for discovery mode, "
              "or (--onnx_results + --hf_results) for explicit mode.")
        return 1

    # ── Load data ─────────────────────────────────────────────────────────────
    print(f"\nLoading ONNX results: {onnx_results_path}")
    onnx_data = load_results_json(onnx_results_path)

    print(f"Loading HF results:   {hf_results_path}")
    hf_data = load_results_json(hf_results_path)

    # ── Output directory ──────────────────────────────────────────────────────
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        task_str = "_".join(task_list) if task_list else "unknown_task"
        out_dir = output_root / "reports" / "vlm" / f"{run_name}_{task_str}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory:     {out_dir}\n")

    # ── Generate summary CSV ──────────────────────────────────────────────────
    all_summary_rows: List[Dict[str, Any]] = []
    for task in task_list:
        rows = build_summary_rows(
            run_name=run_name,
            task=task,
            onnx_results=onnx_data,
            hf_results=hf_data,
            onnx_ts=onnx_ts,
            hf_ts=hf_ts,
        )
        all_summary_rows.extend(rows)

    write_summary_csv(all_summary_rows, out_dir / "comparison_summary.csv")

    # ── Generate per-sample CSV ───────────────────────────────────────────────
    if onnx_samples_path and hf_samples_path:
        print(f"\nLoading ONNX samples: {onnx_samples_path}")
        onnx_samples = load_samples_jsonl(onnx_samples_path)
        print(f"Loading HF samples:   {hf_samples_path}")
        hf_samples = load_samples_jsonl(hf_samples_path)

        sample_rows = build_sample_rows(onnx_samples, hf_samples)
        write_samples_csv(sample_rows, out_dir / "comparison_samples.csv")

        if sample_rows:
            total = len(sample_rows)
            agree_correct = sum(1 for r in sample_rows if r["agreement"] == "agree_correct")
            agree_wrong = sum(1 for r in sample_rows if r["agreement"] == "agree_wrong")
            disagree = sum(1 for r in sample_rows if r["agreement"] == "disagree")
            print(f"\n  Agreement stats ({total} samples):")
            print(f"    Both correct:  {agree_correct:4d}  ({agree_correct/total*100:.1f}%)")
            print(f"    Both wrong:    {agree_wrong:4d}  ({agree_wrong/total*100:.1f}%)")
            print(f"    Disagree:      {disagree:4d}  ({disagree/total*100:.1f}%)")
    else:
        if not onnx_samples_path:
            print("  [samples] ONNX samples file not found — skipping per-sample CSV.")
        if not hf_samples_path:
            print("  [samples] HF samples file not found — skipping per-sample CSV.")

    print(f"\nDone. Reports saved to: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
