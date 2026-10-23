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

import importlib.util
from pathlib import Path

# Load qwen2_vl.py by file path so this module works both as a package member
# and when loaded standalone via importlib (no package context), which is how
# _load_preprocess_plugin in unified_inference.py loads it.
_here = Path(__file__).resolve().parent
_qwen2_vl_path = _here / "qwen2_vl.py"
if _qwen2_vl_path.exists():
    _spec = importlib.util.spec_from_file_location("qwen2_vl", _qwen2_vl_path)
    _qwen2_vl = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_qwen2_vl)
    # Re-export everything qwen2_vl exposes (mirrors "from .qwen2_vl import *")
    for _name in getattr(_qwen2_vl, "__all__", [n for n in dir(_qwen2_vl) if not n.startswith("_")]):
        globals()[_name] = getattr(_qwen2_vl, _name)
