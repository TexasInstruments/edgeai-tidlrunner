"""
Image preprocessor and M-RoPE position encoding for Qwen2-VL / Qwen3-VL.

Uses HuggingFace Qwen2VLImageProcessor directly — preprocessing is bit-for-bit
identical to the HF reference implementation, which is important for accurate
ONNX-vs-HF benchmarking comparisons.

Entry points called by UnifiedInference:
    preprocess_image(image, model_dir)
        -> dict {"pixel_values": float32, "image_grid_thw": int32}

    compute_position_ids(input_ids, proc_out, image_token_id)
        -> int64 [3, 1, seq_len]  (M-RoPE, sections-first layout)
"""

from .qwen2_vl import *
