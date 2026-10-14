#!/usr/bin/env python3
"""
generate_report.py — Consolidate all lm-evaluation-harness results into a
comparison pivot CSV.

Walks the structured results directory produced by ``ti_llm_benchmark/run_eval.py``
(ONNX backend) and ``ti_llm_benchmark/run_hf_eval.py`` (HF native backend) and
emits a clean pivot CSV.

CSV structure
-------------

  ROW hierarchy (Y-axis)
  ----------------------
    model_name   ← base model family name, e.g. "Llama-3.2-1B-Instruct"
      backend    ← "onnx" or "hf"
      precision  ← e.g. "fp16", "int8", "fp32"

  COLUMN hierarchy (X-axis)
  -------------------------
    task_name    ← e.g. "mmlu_abstract_algebra", "arc_challenge"
      <fewshot>  ← sub-column per num_fewshot value, e.g. "0shot", "5shot"

  Each cell = single metric value (best available metric for that task).

Example output::

    model_name                 | backend | precision | mmlu_abstract_algebra |        | arc_challenge |
                               |         |           | 0shot  | 5shot         | 0shot  | 5shot         |
    Llama-3.2-1B-Instruct      | onnx    | fp16      | 0.3200 | 0.4500        | 0.5800 | 0.6200        |
                               | hf      | fp16      | 0.3400 | 0.4700        | 0.5900 | 0.6350        |
                               | onnx    | int8      | 0.3100 | 0.4300        | 0.5700 | 0.6000        |

Expected directory layout::

    <results_dir>/
      <task_group>/
        <model_name>_fp16/         ← ONNX fp16  (run_eval.py)
        <model_name>_int8/         ← ONNX int8  (run_eval.py)
        <model_name>_hf_fp16/      ← HF fp16    (run_hf_eval.py)
          run_YYYYMMDD_HHMMSS/
            results_5shot.json
            run_config.json

Usage
-----
    # Basic — scan ./results, write ./reports/report_<timestamp>.csv
    python ti_llm_benchmark/compare/generate_report.py

    # Custom paths
    python ti_llm_benchmark/compare/generate_report.py \\
        --results_dir /mnt/eval_results \\
        --output      /tmp/consolidated.csv

    # Only keep the latest run per model/task group
    python ti_llm_benchmark/compare/generate_report.py --latest_only

    # Print a summary table to stdout after writing
    python ti_llm_benchmark/compare/generate_report.py --summary
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import re
import sys
from pathlib import Path
from typing import Iterator

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    format="%(levelname)s | %(message)s",
    level=logging.INFO,
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Known precision tokens (last underscore-separated segment of model dir name)
# ---------------------------------------------------------------------------
_PRECISION_TOKENS: set[str] = {
    "fp32", "fp16", "bf16",
    "int8", "int4", "int2",
    "w4a16", "w8a8", "w8a16",
    "q4", "q8", "q4_0", "q4_1", "q8_0",
    "gguf", "ggml",
    "awq", "gptq", "squeezellm",
    "auto",   # HF dtype=auto
}

# Dtype string → short precision token
_DTYPE_TO_PRECISION: dict[str, str] = {
    "float16": "fp16", "float32": "fp32", "bfloat16": "bf16",
    "torch.float16": "fp16", "torch.float32": "fp32", "torch.bfloat16": "bf16",
    "int8": "int8", "int4": "int4",
}

# Non-metric fixed keys inside a task's metric dict
_SKIP_METRIC_KEYS: set[str] = {"alias", "name", "sample_len", "sample_count"}

# Preferred metric order for display (first match wins when a task has multiple)
_METRIC_PREFERENCE = [
    "acc_norm", "acc", "exact_match", "f1",
    "word_perplexity", "byte_perplexity", "bits_per_byte",
    "bleu", "rouge1", "rouge2", "rougeL",
    "pass@1", "pass@10",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_model_dir_name(model_dir_name: str) -> tuple[str, str, str]:
    """Parse a model directory name into ``(model_name, backend, precision)``.

    **ONNX** (written by ``run_eval.py``)::

        <ModelName>_<precision>
        "Llama-3.2-1B-Instruct_fp16"     → ("Llama-3.2-1B-Instruct", "onnx", "fp16")

    **HF** (written by ``run_hf_eval.py``)::

        <ModelName>_hf_<dtype>
        "Llama-3.2-1B-Instruct_hf_fp16"  → ("Llama-3.2-1B-Instruct", "hf", "fp16")
        "Llama-3.2-1B-Instruct_hf_auto"  → ("Llama-3.2-1B-Instruct", "hf", "auto")

    Falls back to ``(model_dir_name, "onnx", "unknown")`` if no pattern matches.
    """
    # Try HF pattern first: ends with _hf_<token>
    # Precision is prefixed with "hf_" so it is visually distinct from ONNX
    # in the CSV (e.g. "hf_fp16" vs "fp16") without needing a backend column.
    hf_match = re.match(r"^(.+)_hf_([^_]+)$", model_dir_name)
    if hf_match:
        model_name  = hf_match.group(1)
        dtype_token = hf_match.group(2).lower()
        base_prec   = _DTYPE_TO_PRECISION.get(dtype_token, dtype_token)
        precision   = f"hf_{base_prec}"   # e.g. "hf_fp16", "hf_bf16", "hf_auto"
        return model_name, "hf", precision

    # Try ONNX pattern: ends with _<known_precision_token>
    parts = model_dir_name.rsplit("_", 1)
    if len(parts) == 2 and parts[1].lower() in _PRECISION_TOKENS:
        return parts[0], "onnx", parts[1].lower()

    # Fallback
    return model_dir_name, "onnx", "unknown"


def _extract_timestamp(run_dir_name: str) -> str:
    """Extract ISO-like timestamp from ``run_YYYYMMDD_HHMMSS`` directory name."""
    m = re.match(r"run_(\d{8})_(\d{6})$", run_dir_name)
    if m:
        d, t = m.group(1), m.group(2)
        return f"{d[:4]}-{d[4:6]}-{d[6:8]}T{t[:2]}:{t[2:4]}:{t[4:6]}"
    return run_dir_name


def _filter_subtasks(task_names: set[str]) -> set[str]:
    """Remove subtask names when their parent group task is also present.

    The lm-eval results JSON contains both group-level aggregated entries
    (e.g. ``mmlu``, ``ceval-valid``) and individual subtask entries
    (e.g. ``mmlu_abstract_algebra``, ``ceval-valid_accountant``).

    This function keeps only the **parent** task when both parent and subtasks
    are present, so the CSV has one column per benchmark group rather than
    hundreds of subtask columns.

    A task ``X`` is considered a subtask of ``Y`` if:
      - ``X.startswith(Y + "_")``  — e.g. ``mmlu_abstract_algebra`` of ``mmlu``
      - ``X.startswith(Y + "-")``  — e.g. ``ceval-valid_accountant`` of ``ceval-valid``
        (note: ``ceval-valid`` itself contains a hyphen, so we check the full prefix)

    If a parent task is NOT present (only subtasks exist), all subtasks are kept
    and averaged into a synthetic parent entry by the caller.

    Args:
        task_names: Set of all task names found across all records.

    Returns:
        Filtered set containing only top-level / parent task names.
    """
    sorted_names = sorted(task_names, key=len)  # shorter names first = parents first
    parents: set[str] = set()
    subtasks: set[str] = set()

    for name in sorted_names:
        # Check if this name is a subtask of any already-identified parent
        is_sub = any(
            name.startswith(p + "_") or name.startswith(p + "-")
            for p in parents
        )
        if is_sub:
            subtasks.add(name)
        else:
            parents.add(name)

    return parents


def _fewshot_label(fewshot: int | str) -> str | None:
    """Convert a fewshot count to a column label, e.g. 5 → '5shot'.

    Returns ``None`` for records where fewshot is unknown/empty — those are
    excluded from the fewshot sub-columns.
    """
    if fewshot == "" or fewshot is None:
        return None
    return f"{fewshot}shot"


def _best_value(metrics: dict) -> float | None:
    """Return the single best numeric metric value from a task's metric dict."""
    candidates: list[tuple[int, str, float]] = []
    for key, value in metrics.items():
        if key in _SKIP_METRIC_KEYS or "stderr" in key or "," not in key:
            continue
        if not isinstance(value, (int, float)):
            continue
        metric_name = key.split(",", 1)[0].strip()
        try:
            pref = _METRIC_PREFERENCE.index(metric_name)
        except ValueError:
            pref = len(_METRIC_PREFERENCE)
        candidates.append((pref, metric_name, float(value)))

    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates[0][2]


# ---------------------------------------------------------------------------
# Core discovery & parsing
# ---------------------------------------------------------------------------

def discover_result_files(results_dir: Path) -> Iterator[tuple[Path, str, str, str]]:
    """Yield ``(json_path, task_group, model_dir_name, run_timestamp)`` tuples.

    Recursively scans the entire ``results_dir`` tree for every ``*.json``
    file that contains a top-level ``"results"`` key.
    """
    if not results_dir.is_dir():
        logger.error(f"Results directory not found: {results_dir}")
        return

    all_json: list[Path] = sorted(results_dir.rglob("*.json"))

    if not all_json:
        logger.warning(f"No JSON files found under: {results_dir}")
        return

    for json_path in all_json:
        if json_path.name in ("run_config.json",):
            continue

        try:
            with open(json_path, encoding="utf-8") as fh:
                import json as _json
                data_peek = _json.load(fh)
            if not isinstance(data_peek, dict) or "results" not in data_peek:
                continue
        except Exception:
            continue

        rel_parts = json_path.relative_to(results_dir).parts

        if len(rel_parts) >= 4:
            task_group     = rel_parts[0]
            model_dir_name = rel_parts[1]
            run_ts = ""
            for part in rel_parts[2:-1]:
                ts = _extract_timestamp(part)
                if ts != part:
                    run_ts = ts
                    break
            if not run_ts:
                run_ts = _extract_timestamp(rel_parts[2])
        elif len(rel_parts) == 3:
            task_group     = rel_parts[0]
            model_dir_name = rel_parts[1]
            run_ts         = ""
        elif len(rel_parts) == 2:
            task_group     = "unknown"
            model_dir_name = rel_parts[0]
            run_ts         = ""
        else:
            task_group     = "unknown"
            model_dir_name = json_path.stem
            run_ts         = ""

        logger.debug(
            f"Found: {json_path.relative_to(results_dir)} "
            f"[task_group={task_group}, model={model_dir_name}]"
        )
        yield json_path, task_group, model_dir_name, run_ts


# ---------------------------------------------------------------------------
# Data record
# ---------------------------------------------------------------------------

class Record:
    """One measurement: (model_name, backend, precision, fewshot, task_name) → value."""

    __slots__ = ("model_name", "backend", "precision", "fewshot", "task_name", "value")

    def __init__(
        self,
        model_name: str,
        backend: str,
        precision: str,
        fewshot: int | str,
        task_name: str,
        value: float,
    ) -> None:
        self.model_name = model_name
        self.backend    = backend
        self.precision  = precision
        self.fewshot    = fewshot
        self.task_name  = task_name
        self.value      = value


def parse_result_file(
    json_path: Path,
    model_dir_name: str,
    task_group: str = "",
) -> list[Record]:
    """Parse one ``results_*.json`` into a list of :class:`Record` objects.

    If the JSON contains only subtasks of ``task_group`` (e.g. all ``mmlu_*``
    entries but no ``mmlu`` parent), a synthetic aggregated record is created
    for ``task_group`` by averaging all subtask values.  This ensures the CSV
    always shows one column per benchmark group (e.g. ``mmlu``) rather than
    dozens of subtask columns.
    """
    try:
        with open(json_path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning(f"Skipping {json_path}: {exc}")
        return []

    task_results: dict = data.get("results", {})
    if not task_results:
        logger.warning(f"No 'results' key in {json_path}")
        return []

    n_shot_map: dict = data.get("n-shot", {})

    model_name, backend, precision = _parse_model_dir_name(model_dir_name)

    # Cross-check precision with config.model_dtype if still unknown
    config = data.get("config", {})
    if precision == "unknown" and config.get("model_dtype"):
        dtype_raw = str(config["model_dtype"]).lower()
        precision = _DTYPE_TO_PRECISION.get(dtype_raw, dtype_raw)

    raw_records: list[Record] = []
    skipped_tasks: list[str] = []

    for task_name, metrics in task_results.items():
        value = _best_value(metrics)

        if value is None:
            skipped_tasks.append(task_name)
            continue

        fewshot = n_shot_map.get(task_name, "")

        raw_records.append(Record(
            model_name = model_name,
            backend    = backend,
            precision  = precision,
            fewshot    = fewshot,
            task_name  = task_name,
            value      = value,
        ))

    if skipped_tasks:
        logger.debug(
            f"  {json_path.name}: {len(skipped_tasks)} tasks had no numeric metrics "
            f"and were skipped: {skipped_tasks[:5]}{'...' if len(skipped_tasks) > 5 else ''}"
        )

    # ------------------------------------------------------------------ #
    # Aggregate subtasks into a parent record when the parent is absent.
    #
    # If task_group is set (e.g. "mmlu") and:
    #   - the parent task (task_group) is NOT in the results, AND
    #   - all tasks in the results are subtasks of task_group
    #     (i.e. they start with task_group + "_" or task_group + "-")
    # → create a synthetic parent record by averaging all subtask values.
    #
    # This handles the common case where lm-eval reports individual subtasks
    # (mmlu_abstract_algebra, mmlu_anatomy, ...) without a rolled-up "mmlu"
    # entry.
    # ------------------------------------------------------------------ #
    if task_group and raw_records:
        task_names_in_json = {r.task_name for r in raw_records}
        parent_present = task_group in task_names_in_json

        if parent_present:
            # Parent aggregate entry exists (e.g. "mmlu" with rolled-up acc).
            # Keep only the parent record and drop all subtask records.
            parent_recs = [r for r in raw_records if r.task_name == task_group]
            subtask_recs = [r for r in raw_records if r.task_name != task_group]
            subtask_count = len(subtask_recs)

            # The group-level entry (e.g. "mmlu") often has fewshot='' in the
            # n-shot map because lm-eval only records fewshot per subtask.
            # Inherit the fewshot from the subtasks so the CSV lookup works.
            if subtask_recs and parent_recs:
                fewshot_counts: dict[str | int, int] = {}
                for r in subtask_recs:
                    fewshot_counts[r.fewshot] = fewshot_counts.get(r.fewshot, 0) + 1
                inherited_fewshot = max(fewshot_counts, key=lambda k: fewshot_counts[k])
                fixed_parents = []
                for pr in parent_recs:
                    if pr.fewshot == "" or pr.fewshot is None:
                        fixed_parents.append(Record(
                            model_name = pr.model_name,
                            backend    = pr.backend,
                            precision  = pr.precision,
                            fewshot    = inherited_fewshot,
                            task_name  = pr.task_name,
                            value      = pr.value,
                        ))
                    else:
                        fixed_parents.append(pr)
                parent_recs = fixed_parents

            if subtask_count > 0:
                logger.info(
                    f"  '{task_group}' parent present — dropped {subtask_count} subtask records."
                )
            return parent_recs

        else:
            # Parent absent — check if all tasks are subtasks of task_group
            all_are_subtasks = all(
                t.startswith(task_group + "_") or t.startswith(task_group + "-")
                for t in task_names_in_json
            )
            if all_are_subtasks:
                avg_value = sum(r.value for r in raw_records) / len(raw_records)
                # Use the most common fewshot value
                fewshot_counts: dict[str | int, int] = {}
                for r in raw_records:
                    fewshot_counts[r.fewshot] = fewshot_counts.get(r.fewshot, 0) + 1
                common_fewshot = max(fewshot_counts, key=lambda k: fewshot_counts[k])

                parent_record = Record(
                    model_name = model_name,
                    backend    = backend,
                    precision  = precision,
                    fewshot    = common_fewshot,
                    task_name  = task_group,
                    value      = avg_value,
                )
                logger.info(
                    f"  Aggregated {len(raw_records)} subtasks of '{task_group}' "
                    f"→ avg={avg_value:.4f}"
                )
                return [parent_record]

    return raw_records


# ---------------------------------------------------------------------------
# Pivot CSV writer
# ---------------------------------------------------------------------------

def _fmt(v: object) -> str:
    """Format a cell value for CSV output."""
    if v is None or (isinstance(v, float) and v != v):  # NaN check
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def write_pivot_csv(records: list[Record], output_path: Path) -> None:
    """Write a pivot-style CSV.

    Row hierarchy   : model_name → backend → precision
    Column hierarchy: task_name  → num_fewshot sub-columns (e.g. 0shot, 5shot)

    Each cell = single metric value.

    The CSV uses a 2-row header block:
      Row 1: [model_name, backend, precision, task1, "", task2, "", ...]
             (task name spans N fewshot sub-columns; blank for extras)
      Row 2: ["", "", "", 0shot, 5shot, 0shot, 5shot, ...]

    Repeated model_name / backend / precision values are left blank for
    visual grouping in a spreadsheet.
    """
    if not records:
        logger.error("No records to write.")
        return

    # All unique tasks — filter out subtasks when parent group task is present
    # e.g. keep "mmlu" but drop "mmlu_abstract_algebra", keep "ceval-valid" but
    # drop "ceval-valid_accountant"
    all_tasks = sorted(_filter_subtasks({r.task_name for r in records}))
    all_tasks_set = set(all_tasks)

    # Filter records to only include parent-level tasks
    records = [r for r in records if r.task_name in all_tasks_set]
    logger.info(f"After subtask filtering: {len(all_tasks)} top-level tasks retained.")

    # All unique fewshot labels (sorted numerically), excluding unknown/empty values
    def _fewshot_sort_key(fs: int | str) -> int:
        try:
            return int(fs)
        except (ValueError, TypeError):
            return 999

    all_fewshots_raw = sorted(
        {r.fewshot for r in records if _fewshot_label(r.fewshot) is not None},
        key=_fewshot_sort_key,
    )
    all_fewshot_labels: list[str] = [_fewshot_label(f) for f in all_fewshots_raw]  # type: ignore[misc]
    n_fewshot = len(all_fewshot_labels)

    # Fallback: if no fewshot info at all, use a single "value" column
    if n_fewshot == 0:
        all_fewshot_labels = ["value"]
        n_fewshot = 1

    # Row keys: (model_name, backend, precision)
    # backend is kept internally for lookup but NOT written to CSV
    all_row_keys = sorted(
        {(r.model_name, r.backend, r.precision) for r in records},
        key=lambda k: (k[0], k[1], k[2]),
    )

    # Build lookup: (model_name, precision, task_name, fewshot_label) → value
    # Records with no fewshot info use "value" as the label (fallback column)
    lookup: dict[tuple[str, str, str, str], float] = {}
    for r in records:
        fs_lbl = _fewshot_label(r.fewshot) or "value"
        key = (r.model_name, r.precision, r.task_name, fs_lbl)
        lookup[key] = r.value  # last write wins for duplicate runs

    # ------------------------------------------------------------------ #
    # Build header rows
    # ------------------------------------------------------------------ #
    row_index_headers = ["model_name", "precision"]

    # Header row 1: task names (first sub-col = task name, rest blank)
    header1 = row_index_headers[:]
    for task in all_tasks:
        header1.append(task)
        header1.extend([""] * (n_fewshot - 1))

    # Header row 2: fewshot sub-column labels per task
    header2 = ["", ""]
    for _ in all_tasks:
        header2.extend(all_fewshot_labels)

    # ------------------------------------------------------------------ #
    # Build data rows
    # ------------------------------------------------------------------ #
    data_rows: list[list[str]] = []
    prev_model = None
    prev_prec  = None

    for model_name, backend, precision in all_row_keys:
        row: list[str] = []

        # Row-index columns — blank repeated values for visual grouping
        row.append(model_name if model_name != prev_model else "")
        row.append(
            precision
            if (model_name, precision) != (prev_model, prev_prec)
            else ""
        )

        prev_model = model_name
        prev_prec  = precision

        # Task × fewshot value cells
        for task in all_tasks:
            for fs_label in all_fewshot_labels:
                val = lookup.get((model_name, precision, task, fs_label))
                row.append(_fmt(val))

        data_rows.append(row)

    # ------------------------------------------------------------------ #
    # Write CSV
    # ------------------------------------------------------------------ #
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header1)
        writer.writerow(header2)
        writer.writerows(data_rows)

    total_cells = len(all_row_keys) * len(all_tasks) * n_fewshot
    filled = sum(
        1 for row in data_rows
        for i, v in enumerate(row)
        if i >= 2 and v != ""
    )
    logger.info(
        f"Wrote pivot CSV: {len(all_row_keys)} rows × "
        f"{len(all_tasks)} tasks × {n_fewshot} fewshot "
        f"({filled}/{total_cells} cells filled) → {output_path}"
    )


# ---------------------------------------------------------------------------
# Optional stdout summary
# ---------------------------------------------------------------------------

def print_summary(records: list[Record]) -> None:
    """Print a compact ASCII table: tasks as columns, model/precision as rows."""
    all_tasks = sorted(_filter_subtasks({r.task_name for r in records}))
    all_row_keys = sorted(
        {(r.model_name, r.backend, r.precision) for r in records},
        key=lambda k: (k[0], k[1], k[2]),
    )

    # Use the first fewshot value found for each (model, precision, task)
    summary_lookup: dict[tuple[str, str, str], float] = {}
    for r in records:
        if r.task_name not in set(all_tasks):
            continue
        key = (r.model_name, r.precision, r.task_name)
        if key not in summary_lookup:
            summary_lookup[key] = r.value

    # Column widths
    row_col = max(
        len("model / precision"),
        max((len(f"{m} / {p}") for m, _, p in all_row_keys), default=0),
    )
    val_col = 7
    max_task_display = 20
    task_display = [t[:max_task_display] for t in all_tasks]
    task_col = max(val_col, max((len(td) for td in task_display), default=val_col))

    sep_parts = ["-" * (row_col + 2)] + ["-" * (task_col + 2) for _ in all_tasks]
    sep = "+" + "+".join(sep_parts) + "+"

    header_parts = [f" {'model / precision':<{row_col}} "]
    header_parts += [f" {td:^{task_col}} " for td in task_display]
    header = "|" + "|".join(header_parts) + "|"

    print("\n=== Consolidated Results Summary ===")
    print(sep)
    print(header)
    print(sep)

    prev_model = None
    for model_name, backend, precision in all_row_keys:
        if model_name != prev_model and prev_model is not None:
            print(sep)
        prev_model = model_name

        row_label = f"{model_name} / {precision}"
        row_parts = [f" {row_label:<{row_col}} "]
        for task in all_tasks:
            val = summary_lookup.get((model_name, precision, task))
            cell = f"{val:.4f}" if val is not None else ""
            row_parts.append(f" {cell:^{task_col}} ")
        print("|" + "|".join(row_parts) + "|")

    print(sep)
    print(f"\nTotal rows   : {len(all_row_keys)}")
    print(f"Total tasks  : {len(all_tasks)}")
    print(f"Total records: {len(records):,}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Consolidate lm-evaluation-harness results into a comparison pivot CSV.\n\n"
            "Row hierarchy   : model_name → precision\n"
            "Column hierarchy: task_name  → num_fewshot sub-columns\n\n"
            "Supports both ONNX (run_eval.py) and HF (run_hf_eval.py) results.\n"
            "ALL tasks found in the results JSON are reported."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--results_dir",
        default="eval_results/llm",
        metavar="DIR",
        help=(
            "Root directory containing structured LLM evaluation results. "
            "Expected layout: <results_dir>/<model_name>/onnx/<variant>/<task>/run_*/results_*.json  "
            "[default: eval_results/llm]"
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help=(
            "Path for the output CSV file. "
            "Defaults to eval_results/reports/llm/report_<timestamp>.csv"
        ),
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        default=False,
        help="Print a compact ASCII summary table to stdout after writing the CSV.",
    )
    parser.add_argument(
        "--latest_only",
        action="store_true",
        default=True,
        help=(
            "For each (task_group, model_name) pair, only include results from "
            "the most recent run directory."
        ),
    )
    parser.add_argument(
        "--verbosity",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.  [default: INFO]",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.getLogger().setLevel(getattr(logging, args.verbosity))

    results_dir = Path(args.results_dir).resolve()

    if args.output:
        output_path = Path(args.output)
    else:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = results_dir.parent / "reports" / "llm" / f"report_{ts}.csv"

    logger.info(f"Scanning results directory: {results_dir}")

    # ------------------------------------------------------------------ #
    # Discover all result files, grouped by
    # (task_group, model_dir_name, fewshot_suffix)
    #
    # The fewshot suffix is extracted from the results filename:
    #   results_5shot.json  → "5shot"
    #   results_0shot.json  → "0shot"
    #   results_default_shot.json → "default_shot"
    #
    # Grouping by fewshot ensures that --latest_only keeps the most recent
    # run for EACH fewshot variant independently, so all fewshot columns
    # are preserved in the CSV even when latest_only is True.
    # ------------------------------------------------------------------ #
    def _fewshot_suffix(json_path: Path) -> str:
        """Extract the fewshot suffix from a results filename."""
        stem = json_path.stem  # e.g. "results_5shot"
        m = re.match(r"results_(.+)$", stem)
        return m.group(1) if m else stem

    grouped: dict[tuple[str, str, str], list[tuple[Path, str]]] = {}
    for json_path, task_group, model_dir_name, run_ts in discover_result_files(results_dir):
        fs_suffix = _fewshot_suffix(json_path)
        key = (task_group, model_dir_name, fs_suffix)
        grouped.setdefault(key, []).append((json_path, run_ts))

    if not grouped:
        logger.error(
            f"No results_*.json files found under '{results_dir}'. "
            "Run ti_llm_benchmark/run_eval.py or ti_llm_benchmark/run_hf_eval.py first."
        )
        return 1

    # ------------------------------------------------------------------ #
    # Optionally keep only the latest run per (task_group, model, fewshot)
    #
    # This preserves ALL fewshot variants (0shot, 5shot, etc.) while
    # deduplicating multiple re-runs of the same fewshot count.
    # ------------------------------------------------------------------ #
    if args.latest_only:
        grouped = {
            key: [sorted(entries, key=lambda e: e[0].parent.name)[-1]]
            for key, entries in grouped.items()
        }
        logger.info(
            "--latest_only: keeping the most recent run per "
            "(model, task_group, fewshot) — all fewshot variants preserved."
        )

    # ------------------------------------------------------------------ #
    # Parse all files and collect records
    # ------------------------------------------------------------------ #
    all_records: list[Record] = []

    for (task_group, model_dir_name, _fs_suffix), entries in sorted(grouped.items()):
        for json_path, run_ts in entries:
            recs = parse_result_file(
                json_path=json_path,
                model_dir_name=model_dir_name,
                task_group=task_group,
            )
            all_records.extend(recs)
            logger.info(f"  [{model_dir_name}] {json_path.name} → {len(recs)} tasks")

    if not all_records:
        logger.error("No metric rows extracted. Check that results JSON files are valid.")
        return 1

    # ------------------------------------------------------------------ #
    # Write pivot CSV
    # ------------------------------------------------------------------ #
    write_pivot_csv(all_records, output_path)

    # ------------------------------------------------------------------ #
    # Optional summary
    # ------------------------------------------------------------------ #
    if args.summary:
        print_summary(all_records)

    print(f"\nReport written to: {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
