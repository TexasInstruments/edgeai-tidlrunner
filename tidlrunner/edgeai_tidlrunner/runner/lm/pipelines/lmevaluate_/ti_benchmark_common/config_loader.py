"""YAML config loading and CLI-merge utilities for LLM/VLM benchmark scripts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

# VLM model-args keys that get serialized into lmms-eval's --model_args string.
_VLM_MODEL_ARGS_KEYS = (
    "model_dir",
    "temperature",
    "execution_provider",
    "device_id",
    "max_new_tokens",
    "min_pixels",
    "max_pixels",
)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML benchmark config file and return a flat dict.

    Raises FileNotFoundError if the path doesn't exist, and ValueError if
    required keys are missing.
    """
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required for config files. "
            "Install with: pip install pyyaml"
        ) from exc

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Config file must be a YAML mapping, got: {type(data).__name__}")

    if "type" not in data:
        raise ValueError("Config file must specify 'type: llm' or 'type: vlm'")

    bench_type = data["type"]
    if bench_type not in ("llm", "vlm"):
        raise ValueError(f"Config 'type' must be 'llm' or 'vlm', got: {bench_type!r}")

    return data


def merge_cli_over_config(
    config: dict[str, Any],
    cli_ns: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> dict[str, Any]:
    """Override config values with any CLI arg that was explicitly set.

    A CLI arg is considered "explicitly set" when it differs from its argparse
    default.  This lets users pass a config file for most settings and override
    individual values on the command line without editing the file.
    """
    merged = dict(config)
    for action in parser._actions:
        dest = action.dest
        if dest == "help":
            continue
        cli_val = getattr(cli_ns, dest, None)
        default_val = action.default
        # store_true/store_false: only override if explicitly toggled
        if isinstance(action, argparse._StoreTrueAction):
            if cli_val is True:
                merged[dest] = True
        elif isinstance(action, argparse._StoreFalseAction):
            if cli_val is False:
                merged[dest] = False
        elif cli_val is not None and cli_val != default_val:
            merged[dest] = cli_val
    return merged


def build_vlm_model_args(config: dict[str, Any]) -> str:
    """Serialize VLM config keys into lmms-eval's --model_args key=value string."""
    parts = []
    for key in _VLM_MODEL_ARGS_KEYS:
        val = config.get(key)
        if val is not None:
            parts.append(f"{key}={val}")
    return ",".join(parts)


def build_vlm_dispatch_argv(config: dict[str, Any], output_path: str) -> list[str]:
    """Build sys.argv list for the lmms-eval dispatch call from a merged config."""
    argv = [
        "--model", "onnx_vlm",
        "--model_args", build_vlm_model_args(config),
        "--tasks", str(config["tasks"]),
        "--batch_size", str(config.get("batch_size", 1)),
        "--output_path", output_path,
    ]
    if config.get("limit") is not None:
        argv += ["--limit", str(config["limit"])]
    if config.get("log_samples"):
        argv.append("--log_samples")
    if config.get("verbosity", "INFO") != "INFO":
        argv += ["--verbosity", config["verbosity"]]
    return argv
