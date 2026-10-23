# Copyright (c) 2018-2025, Texas Instruments
# All Rights Reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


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

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image


def _compute_safe_max_pixels(
    model_dir: Path,
    user_max_pixels: Optional[int],
    max_vision_patches: Optional[int],
) -> Optional[int]:
    """Clamp max_pixels to the vision encoder's positional-embedding grid limit.

    max_vision_patches comes from inspecting the ONNX vision encoder's
    positional embedding weight shape. Exceeding it causes a shape broadcast
    error inside the encoder.
    """
    if max_vision_patches is None:
        return user_max_pixels

    proc_dir = _find_processor_dir(model_dir)
    cfg_path = proc_dir / "preprocessor_config.json"
    patch_size = 16
    if cfg_path.exists():
        try:
            with open(cfg_path) as f:
                patch_size = json.load(f).get("patch_size", 16)
        except Exception:
            pass

    side     = int(math.isqrt(max_vision_patches))
    safe_max = (side * patch_size) ** 2

    if user_max_pixels is not None and user_max_pixels <= safe_max:
        return user_max_pixels

    if user_max_pixels is not None and user_max_pixels > safe_max:
        print(
            f"[QwenVL] max_pixels={user_max_pixels} exceeds vision encoder grid limit "
            f"(max {side}×{side} unmerged patches → {safe_max} px). "
            f"Clamping to {safe_max}."
        )
    return safe_max


class QwenVLProcessor:
    """
    Image processor for Qwen2-VL / Qwen3-VL.

    Wraps transformers.Qwen2VLImageProcessor so preprocessing is bit-for-bit
    identical to the HF reference — important for ONNX vs HF accuracy comparison.

    Parameters
    ----------
    model_dir : str or Path
    min_pixels, max_pixels : int, optional
        Override the bounds from preprocessor_config.json.
    max_vision_patches : int, optional
        Maximum unmerged patches the ONNX vision encoder can accept.
        Used to clamp max_pixels automatically.
    """

    def __init__(
        self,
        model_dir: str,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        max_vision_patches: Optional[int] = None,
    ) -> None:
        try:
            from transformers import Qwen2VLImageProcessor as _HFProcessor
        except ImportError as exc:
            raise ImportError(
                "transformers is required for QwenVLProcessor. "
                "Install with: pip install transformers"
            ) from exc

        self._model_dir = Path(model_dir)
        proc_dir = _find_processor_dir(self._model_dir)
        effective_max = _compute_safe_max_pixels(
            proc_dir, max_pixels, max_vision_patches
        )

        kwargs: dict = {}
        if min_pixels is not None:
            kwargs["min_pixels"] = min_pixels
        if effective_max is not None:
            kwargs["max_pixels"] = effective_max

        self._proc = _HFProcessor.from_pretrained(str(proc_dir), **kwargs)

        size   = getattr(self._proc, "size", {})
        min_px = getattr(size, "shortest_edge", None) or kwargs.get("min_pixels", "default")
        max_px = getattr(size, "longest_edge",  None) or kwargs.get("max_pixels", "default")
        print(f"[QwenVL] Qwen2VLImageProcessor loaded  "
              f"(min_pixels={min_px}, max_pixels={max_px})")

    def __call__(self, images: List[Image.Image]) -> dict:
        """
        Returns
        -------
        dict:
            pixel_values   : float32 [total_patches, flat_patch_dim]
            image_grid_thw : int32   [num_images, 3]
        """
        if isinstance(images, Image.Image):
            images = [images]
        out = self._proc(images=images, return_tensors="np")
        return {
            "pixel_values":   np.asarray(out["pixel_values"],   dtype=np.float32),
            "image_grid_thw": np.asarray(out["image_grid_thw"], dtype=np.int32),
        }


def _find_processor_dir(model_dir: Path) -> Path:
    """
    Find the directory containing the image processor config.

    For split-layout models the processor config (preprocessor_config.json /
    processor_config.json) may live in a sub-directory (e.g. visual/) rather
    than at the model root.
    """
    model_dir = Path(model_dir)
    for name in ("preprocessor_config.json", "processor_config.json"):
        if (model_dir / name).exists():
            return model_dir
        for sub in sorted(model_dir.iterdir()):
            if sub.is_dir() and (sub / name).exists():
                return sub
    return model_dir


def preprocess_image(image: Image.Image, model_dir: Path) -> dict:
    """
    Preprocess one image for the Qwen-VL vision encoder using HF Qwen2VLImageProcessor.

    Returns
    -------
    dict:
        pixel_values   : float32 [total_patches, flat_patch_dim]
        image_grid_thw : int32   [1, 3]
    """
    from transformers import Qwen2VLImageProcessor as _HFProc
    proc_dir = _find_processor_dir(model_dir)
    proc = _HFProc.from_pretrained(str(proc_dir))
    out  = proc(images=[image], return_tensors="np")
    return {
        "pixel_values":   np.asarray(out["pixel_values"],   dtype=np.float32),
        "image_grid_thw": np.asarray(out["image_grid_thw"], dtype=np.int32),
    }


def compute_mrope_position_ids(
    input_ids: np.ndarray,
    image_grid_thw: Optional[np.ndarray],
    image_token_id: int,
    spatial_merge_size: int = 2,
    position_ids_shape: str = "sections_first_3d",
) -> np.ndarray:
    """Compute M-RoPE 3D position IDs for Qwen3-VL / Qwen2.5-VL.

    Text tokens: all three dimensions carry the same sequential position
                 (identical to standard 1-D RoPE).
    Image tokens: dim-0 = temporal (0 for still images),
                  dim-1 = row index within the merged patch grid,
                  dim-2 = column index within the merged patch grid.
    Text after image: offset by max(H_grid, W_grid) to avoid collision.

    Parameters
    ----------
    input_ids : int64 [1, seq_len]
        Token IDs after image placeholder expansion (one <|image_pad|> per patch).
    image_grid_thw : int [num_images, 3] or None
        (temporal, H_unmerged, W_unmerged) per image.
    image_token_id : int
        Token ID of the image pad token (e.g. 151655 for Qwen3-VL).
    spatial_merge_size : int
        Spatial merge factor (2 for Qwen3-VL).
    position_ids_shape : str
        "sections_first_3d" → [3, 1, seq_len] (default, matches infer_onnx_unified)
        "batch_first_3d"    → [1, 3, seq_len]
    """
    ids_flat = input_ids[0]
    seq_len  = len(ids_flat)

    def _plain(n):
        pos     = np.arange(n, dtype=np.int64)
        stacked = np.stack([pos, pos, pos], axis=0)
        return stacked[:, np.newaxis, :] if position_ids_shape == "sections_first_3d" \
               else stacked[np.newaxis, ...]

    if image_grid_thw is None:
        return _plain(seq_len)

    image_positions = np.where(ids_flat == image_token_id)[0]
    if len(image_positions) == 0:
        return _plain(seq_len)

    T_grid         = int(image_grid_thw[0, 0])
    H_grid         = int(image_grid_thw[0, 1]) // spatial_merge_size
    W_grid         = int(image_grid_thw[0, 2]) // spatial_merge_size
    num_img_tokens = T_grid * H_grid * W_grid

    img_start = int(image_positions[0])
    n_before  = img_start
    n_after   = seq_len - img_start - num_img_tokens

    t_bef = h_bef = w_bef = np.arange(n_before, dtype=np.int64)

    rows  = np.repeat(np.arange(H_grid, dtype=np.int64), W_grid)
    cols  = np.tile(  np.arange(W_grid, dtype=np.int64), H_grid)
    t_img = np.full(num_img_tokens, n_before, dtype=np.int64)
    h_img = rows + n_before
    w_img = cols + n_before

    offset = n_before + max(H_grid, W_grid)
    t_aft  = h_aft = w_aft = np.arange(offset, offset + n_after, dtype=np.int64)

    t_all = np.concatenate([t_bef, t_img, t_aft])
    h_all = np.concatenate([h_bef, h_img, h_aft])
    w_all = np.concatenate([w_bef, w_img, w_aft])

    stacked = np.stack([t_all, h_all, w_all], axis=0)
    return stacked[:, np.newaxis, :] if position_ids_shape == "sections_first_3d" \
           else stacked[np.newaxis, ...]


def compute_position_ids(
    input_ids: np.ndarray,
    proc_out: dict,
    image_token_id: int,
) -> np.ndarray:
    """
    Entry point called by UnifiedInference for Qwen-VL M-RoPE position IDs.

    Parameters
    ----------
    input_ids     : int64 [1, seq_len] — token IDs with image pad tokens expanded
    proc_out      : dict returned by preprocess_image (must contain image_grid_thw)
    image_token_id: int — image pad token ID from infer_config.json

    Returns
    -------
    int64 [3, 1, seq_len]  (sections_first layout used by infer_onnx_unified)
    """
    grid = proc_out.get("image_grid_thw")
    if grid is not None:
        grid = np.asarray(grid, dtype=np.int64)
    return compute_mrope_position_ids(
        np.asarray(input_ids, dtype=np.int64),
        grid,
        image_token_id,
        position_ids_shape="sections_first_3d",
    )
