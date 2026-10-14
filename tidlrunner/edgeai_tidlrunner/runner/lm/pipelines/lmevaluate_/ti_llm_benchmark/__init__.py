"""
ti_llm_benchmark: TI-specific LM evaluation extensions.

Provides an isolated ONNX Runtime backend for benchmarking ONNX models
using the lm-evaluation-harness framework without modifying the original
harness code.

Usage:
    from ti_llm_benchmark.backends.onnx_lm import OnnxLM
    import lm_eval

    lm = OnnxLM(pretrained="model.onnx", tokenizer="meta-llama/Llama-3.2-1B")
    results = lm_eval.simple_evaluate(model=lm, tasks=["mmlu"], num_fewshot=5)
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
