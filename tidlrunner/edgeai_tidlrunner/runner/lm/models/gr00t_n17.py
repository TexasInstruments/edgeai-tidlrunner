# Copyright (c) 2018-2026, Texas Instruments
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
#   this software without specific prior written permission.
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
NumPy preprocessing for GR00T N1.7.

Reproduces what Gr00tN1d7Processor.process_observation (Isaac-GR00T) and Qwen3VLForConditionalGeneration
.get_rope_index do outside the ONNX graphs (see edgeai-modeloptimization .../export/direct/gr00t_n17/
onnxrt_inference.py), for one observation and the eval (not training) transforms:

  State   per key: (v - q01) / (q99 - q01) * 2 - 1 (0 where q01 == q99), clipped to [-1, 1] (statistics.json,
          use_percentiles), concatenated over state_keys and zero-padded to max_state_dim -> [1, 1, max_state_dim]
  Images  per camera: SmallestMaxSize(256, INTER_AREA) -> center crop (crop_fraction) -> SmallestMaxSize(256,
          INTER_AREA), then the Qwen3-VL image processor (normalize with 0.5/0.5, 16x16 patches, temporal
          patch 2) -> pixel_values [num_cameras * patches, 1536]. The vision encoder has the patch grid baked in.
  Text    lowercase and strip punctuation, then the Qwen3-VL chat template with one image per camera
          before the text -> input_ids / attention_mask
  RoPE    3D position ids [3, 1, seq_len]; every image gets its own span (text advances by 1, an image by
          max(h, w) of its merged grid)

The HF processor (tokenizer, chat template, image processor) is loaded by name from vla_config["tokenizer_name"].
"""

import json
import re
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Sequence

import cv2


def _smallest_max_size(img: np.ndarray, size: int) -> np.ndarray:
    """Resize so the shorter edge is `size` (albumentations SmallestMaxSize, INTER_AREA)."""
    h, w = img.shape[:2]
    scale = size / min(h, w)
    if scale == 1.0:
        return img
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def _center_crop(img: np.ndarray, fraction: float) -> np.ndarray:
    h, w = img.shape[:2]
    ch, cw = max(1, int(h * fraction)), max(1, int(w * fraction))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return img[y0:y0 + ch, x0:x0 + cw]


def compute_position_ids(input_ids: np.ndarray, image_grid_thw: np.ndarray, image_token_id: int,
                         spatial_merge_size: int = 2) -> np.ndarray:
    """3D position ids [3, 1, seq_len] for a batch of one (Qwen3-VL get_rope_index, images only)."""
    ids = input_ids[0]
    grids = iter(np.asarray(image_grid_thw, dtype=np.int64))
    parts: List[np.ndarray] = []
    next_pos, i = 0, 0
    while i < len(ids):
        if ids[i] != image_token_id:
            j = i
            while j < len(ids) and ids[j] != image_token_id:
                j += 1
            parts.append(np.broadcast_to(np.arange(next_pos, next_pos + j - i), (3, j - i)))
            next_pos += j - i
        else:
            t, h, w = (int(v) for v in next(grids))
            h, w = h // spatial_merge_size, w // spatial_merge_size
            n = t * h * w
            assert (ids[i:i + n] == image_token_id).all(), "image tokens do not match image_grid_thw"
            parts.append(np.stack([np.repeat(np.arange(t), h * w),
                                   np.tile(np.repeat(np.arange(h), w), t),
                                   np.tile(np.arange(w), t * h)]) + next_pos)
            next_pos += max(t, h, w)
            j = i + n
        i = j
    return np.concatenate(parts, axis=1).astype(np.int64)[:, np.newaxis, :]


class Gr00tN17Preprocessor:
    """Observation (images, task, state) -> inputs of the GR00T N1.7 ONNX pipeline, from vla_config."""

    def __init__(self, model_dir: Path, vla_config: Dict[str, Any]):
        from transformers import AutoProcessor
        self.cfg = vla_config
        self.processor = AutoProcessor.from_pretrained(vla_config["tokenizer_name"])
        self.image_token_id = self.processor.image_token_id
        self.merge_size = self.processor.image_processor.merge_size

        stats = json.load(open(Path(model_dir) / "statistics.json"))[vla_config["embodiment_tag"]]["state"]
        self.state_min = np.concatenate([np.asarray(stats[k]["q01"], np.float32) for k in vla_config["state_keys"]])
        self.state_max = np.concatenate([np.asarray(stats[k]["q99"], np.float32) for k in vla_config["state_keys"]])

    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        """Raw state [state_dim] -> [1, 1, max_state_dim] float32."""
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        rng = self.state_max - self.state_min
        valid = ~np.isclose(self.state_max, self.state_min)
        norm = np.zeros_like(state)
        norm[valid] = 2.0 * (state[valid] - self.state_min[valid]) / rng[valid] - 1.0
        out = np.zeros((1, 1, self.cfg["max_state_dim"]), dtype=np.float32)
        out[0, 0, :len(norm)] = np.clip(norm, -1.0, 1.0)
        return out

    def transform_image(self, image: np.ndarray) -> np.ndarray:
        size = self.cfg["image_height"]
        img = np.asarray(image, dtype=np.uint8)
        img = _smallest_max_size(img, size)
        img = _center_crop(img, self.cfg["crop_fraction"])
        return _smallest_max_size(img, size)

    def __call__(self, images: Sequence[np.ndarray], task: str, state: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Args:
            images: HWC uint8 images, one per camera in vla_config["image_keys"] order
            task:   task description
            state:  raw state [state_dim]
        Returns:
            input_ids / attention_mask [1, seq] int64, pixel_values [cameras*patches, 1536] float32,
            position_ids [3, 1, seq] int64, state [1, 1, max_state_dim] float32
        """
        if len(images) != len(self.cfg["image_keys"]):
            raise ValueError(f"Got {len(images)} images; model has cameras {self.cfg['image_keys']}")
        frames = [self.transform_image(im) for im in images]
        language = re.sub(r"[^\w\s]", "", task.lower())
        conversation = [{"role": "user", "content": [*[{"type": "image"} for _ in frames],
                                                     {"type": "text", "text": language}]}]
        text = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
        # "pt" then NumPy: the fast image processor of some transformers versions only returns torch tensors
        out = {k: v.numpy() for k, v in self.processor(text=[text], images=frames, return_tensors="pt").items()}
        input_ids = out["input_ids"].astype(np.int64)
        return {
            "input_ids":      input_ids,
            "attention_mask": out["attention_mask"].astype(np.int64),
            "pixel_values":   out["pixel_values"].astype(np.float32),
            "position_ids":   compute_position_ids(input_ids, out["image_grid_thw"], self.image_token_id,
                                                   self.merge_size),
            "state":          self.normalize_state(state),
        }


def preprocess_image(images, model_dir: Path) -> dict:
    """Entry point required by the preprocess-plugin loader; GR00T uses Gr00tN17Preprocessor instead."""
    raise NotImplementedError("GR00T N1.7 preprocessing needs the task and state: use Gr00tN17Preprocessor")
