"""
ONNX session utilities for the lm-evaluation-harness LLM backend.

Provides:
  - _log_softmax()       — numerically stable log-softmax (pure NumPy)
  - _resolve_providers() — map device shorthand → ORT provider list
  - _load_genai_config() — load genai_config.json (BOS/EOS token IDs)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

eval_logger = logging.getLogger(__name__)


def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax over *axis*.

    Equivalent to ``scipy.special.log_softmax`` or
    ``torch.nn.functional.log_softmax`` — no external dependencies.
    """
    x_max = np.max(x, axis=axis, keepdims=True)
    shifted = x - x_max
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - log_sum_exp


def _resolve_providers(
    ort: Any,
    device: str | None,
) -> tuple[list[str], list[dict]]:
    """Map a ``device`` shorthand string to ORT provider list + options.

    Args:
        ort:    The imported ``onnxruntime`` module.
        device: ``"auto"``, ``"cpu"``, ``"cuda"``, ``"gpu"``, or ``"cuda:N"``.

    Returns:
        ``(providers, provider_options)`` ready for ``ort.InferenceSession``.
    """
    available: list[str] = ort.get_available_providers()

    def _cuda_available() -> bool:
        return "CUDAExecutionProvider" in available

    device_lower = (device or "auto").lower().strip()
    cuda_device_id: int = 0
    if ":" in device_lower:
        parts = device_lower.split(":", 1)
        device_lower = parts[0]
        try:
            cuda_device_id = int(parts[1])
        except ValueError:
            eval_logger.warning(
                f"Could not parse device index from '{device}'; using device 0."
            )

    if device_lower in ("cuda", "gpu"):
        if not _cuda_available():
            eval_logger.warning(
                f"Requested device='{device}' but CUDAExecutionProvider is not "
                "available in this onnxruntime build. Falling back to CPU. "
                "Install onnxruntime-gpu for CUDA support."
            )
            return ["CPUExecutionProvider"], [{}]
        eval_logger.info(f"Using CUDAExecutionProvider (device_id={cuda_device_id})")
        return (
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
            [{"device_id": cuda_device_id}, {}],
        )

    if device_lower == "cpu":
        eval_logger.info("Using CPUExecutionProvider")
        return ["CPUExecutionProvider"], [{}]

    # "auto" or unrecognised
    if _cuda_available():
        eval_logger.info(f"Auto-selected CUDAExecutionProvider (device_id={cuda_device_id})")
        return (
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
            [{"device_id": cuda_device_id}, {}],
        )
    eval_logger.info("CUDAExecutionProvider not available — using CPUExecutionProvider")
    return ["CPUExecutionProvider"], [{}]


def _load_genai_config(model_dir: str) -> dict[str, Any]:
    """Load ``genai_config.json`` from *model_dir* if it exists.

    ``genai_config.json`` is written by ``onnxruntime-genai`` alongside the
    exported ``.onnx`` file and is the authoritative source for BOS/EOS token
    IDs (the bundled ``tokenizer_config.json`` may use a non-standard backend
    class that does not expose these IDs as Python attributes).

    Returns an empty dict if the file is absent or unreadable.
    """
    cfg_path = Path(model_dir) / "genai_config.json"
    if not cfg_path.is_file():
        return {}
    try:
        with cfg_path.open("r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        eval_logger.info(f"Loaded genai_config.json from {cfg_path}")
        return cfg
    except Exception as exc:
        eval_logger.warning(
            f"Could not parse {cfg_path}: {exc}. Token-ID defaults will be used."
        )
        return {}
