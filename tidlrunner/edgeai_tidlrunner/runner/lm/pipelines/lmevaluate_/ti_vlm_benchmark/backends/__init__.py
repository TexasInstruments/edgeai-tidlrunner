"""
ti_vlm_benchmark model backends.

Importing this package registers all ONNX model backends into the
lmms-eval MODEL_REGISTRY via the @register_model decorator.
"""

from ti_vlm_benchmark.backends.onnx_vlm import OnnxVLMModel  # noqa: F401

__all__ = ["OnnxVLMModel"]
