"""Shared path/naming helpers used by both LLM and VLM benchmark scripts."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

# Precision tokens scanned in priority order (most specific first).
_PRECISION_TOKENS = ("nvfp4", "fp16", "bf16", "fp8", "int8", "int4", "fp32")


def resolve_model_family(model_dir: Path, explicit: str | None = None) -> str:
    """Return the model family name for use in output directory paths.

    Priority: explicit argument > ``_name_or_path`` in config.json /
    tokenizer_config.json > parent directory name (for LLM, where the model
    dir is the precision tier) > directory name.
    """
    if explicit:
        return explicit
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
    # For LLM the model dir is the precision tier (e.g. Llama-1B/fp16/model.onnx),
    # so the family name lives one level up.
    parent = model_dir.parent.name
    if parent and parent != ".":
        return parent
    return model_dir.name


def resolve_variant(model_dir: Path, explicit: str | None = None) -> str:
    """Return the precision/variant token for use in output directory paths.

    Scans the directory name for known precision tokens.  Falls back to 'fp32'.
    """
    if explicit:
        return explicit
    name = model_dir.name.lower()
    for token in _PRECISION_TOKENS:
        if token in name:
            return token
    return "fp32"


def make_run_dir(base_dir: Path) -> Path:
    """Return a timestamped run directory path (not yet created)."""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return base_dir / f"run_{ts}"
