"""
ti_llm_benchmark model backends.

Available backends:
    OnnxLM  - ONNX Runtime backend for loglikelihood tasks (MMLU, ARC, HellaSwag, etc.)
"""

from ti_llm_benchmark.backends.onnx_lm import OnnxLM

__all__ = ["OnnxLM"]
