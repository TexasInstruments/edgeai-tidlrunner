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
Pure NumPy/PIL image preprocessor for the SmolVLM model family.

Shared by all SmolVLM variants (256M, 500M, etc.).
Referenced via infer_config.json: vision_encoder.preprocessor = "smolvlm"
Called by UnifiedInference as a fallback when AutoProcessor is unavailable.
Interface: preprocess_image(image, model_dir) -> dict of numpy arrays.
"""

import json
import math
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Dict, List, Tuple


class SmolVLMImageProcessorNumpy:
    """
    Lightweight NumPy-only image processor for SmolVLM2.

    Replicates SmolVLMImageProcessor preprocessing without PyTorch:
      1. Convert to RGB
      2. Resize (longest edge to size)
      3. Split into tiles (1 global thumbnail + local crops)
      4. Rescale pixels to [0, 1]
      5. Normalize (mean/std)
      6. Pad each tile to image_size × image_size
    """

    _RESAMPLE_MAP = {0: Image.NEAREST, 1: Image.LANCZOS, 2: Image.BILINEAR, 3: Image.BICUBIC}

    def __init__(self, model_dir: Path):
        model_dir = Path(model_dir)
        pp_path  = model_dir / "preprocessor_config.json"
        cfg_path = model_dir / "config.json"

        if pp_path.exists():
            with open(pp_path) as f:
                pp = json.load(f)
            self.do_convert_rgb    = pp.get("do_convert_rgb", True)
            self.do_resize         = pp.get("do_resize", True)
            self.do_rescale        = pp.get("do_rescale", True)
            self.do_normalize      = pp.get("do_normalize", True)
            self.do_pad            = pp.get("do_pad", True)
            self.do_image_splitting = pp.get("do_image_splitting", True)
            self.image_mean        = np.array(pp.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
            self.image_std         = np.array(pp.get("image_std",  [0.5, 0.5, 0.5]), dtype=np.float32)
            self.rescale_factor    = pp.get("rescale_factor", 1.0 / 255.0)
            self.max_image_size    = pp.get("max_image_size", {}).get("longest_edge", 512)
            self.size              = pp.get("size", {}).get("longest_edge", 2048)
            self.resample          = pp.get("resample", 1)
        else:
            self.do_convert_rgb = self.do_resize = self.do_rescale = True
            self.do_normalize = self.do_pad = self.do_image_splitting = True
            self.image_mean     = np.array([0.5, 0.5, 0.5], dtype=np.float32)
            self.image_std      = np.array([0.5, 0.5, 0.5], dtype=np.float32)
            self.rescale_factor = 1.0 / 255.0
            self.max_image_size = 512
            self.size           = 2048
            self.resample       = 1

        if cfg_path.exists():
            with open(cfg_path) as f:
                cfg = json.load(f)
            vc = cfg.get("vision_config", {})
            self.patch_size  = vc.get("patch_size", 16)
            self.image_size  = vc.get("image_size", 512)
        else:
            self.patch_size = 16
            self.image_size = 512

    def _resample(self):
        return self._RESAMPLE_MAP.get(self.resample, Image.LANCZOS)

    def _resize_longest(self, img: Image.Image, target: int) -> Image.Image:
        w, h = img.size
        if w >= h:
            nw, nh = target, max(1, int(h * target / w))
        else:
            nh, nw = target, max(1, int(w * target / h))
        return img.resize((nw, nh), self._resample())

    def _pad_to(self, arr: np.ndarray, th: int, tw: int) -> Tuple[np.ndarray, np.ndarray]:
        h, w, c = arr.shape
        padded = np.zeros((th, tw, c), dtype=arr.dtype)
        padded[:h, :w] = arr
        mask = np.zeros((th, tw), dtype=bool)
        mask[:h, :w] = True
        return padded, mask

    def _split_tiles(self, img: Image.Image) -> List[Image.Image]:
        w, h   = img.size
        ts     = self.max_image_size
        tiles  = [self._resize_longest(img, ts)]  # global thumbnail first
        if w > ts or h > ts:
            cols = min(math.ceil(w / ts), 4)
            rows = min(math.ceil(h / ts), 4)
            tw, th = w // cols, h // rows
            for r in range(rows):
                for c in range(cols):
                    crop = img.crop((c * tw, r * th,
                                     min((c + 1) * tw, w), min((r + 1) * th, h)))
                    tiles.append(self._resize_longest(crop, ts))
        return tiles

    def _process_tile(self, img: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.array(img, dtype=np.float32)
        if self.do_rescale:
            arr = arr * self.rescale_factor
        if self.do_normalize:
            arr = (arr - self.image_mean) / self.image_std
        ts  = self.image_size
        h, w = arr.shape[:2]
        if self.do_pad and (h != ts or w != ts):
            arr, mask = self._pad_to(arr, ts, ts)
        else:
            mask = np.ones((h, w), dtype=bool)
        return arr.transpose(2, 0, 1), mask  # (C, H, W), (H, W)

    def __call__(self, image: Image.Image, return_tensors: str = "np") -> Dict[str, np.ndarray]:
        if self.do_convert_rgb and image.mode != "RGB":
            image = image.convert("RGB")
        if self.do_resize and max(image.size) > self.size:
            image = self._resize_longest(image, self.size)
        tiles = self._split_tiles(image) if self.do_image_splitting \
                else [self._resize_longest(image, self.max_image_size)]

        pv_list, mask_list = zip(*[self._process_tile(t) for t in tiles])
        pixel_values      = np.stack(pv_list,   axis=0)[np.newaxis]  # [1, T, C, H, W]
        pixel_attn_mask   = np.stack(mask_list, axis=0)[np.newaxis]  # [1, T, H, W]
        return {"pixel_values": pixel_values, "pixel_attention_mask": pixel_attn_mask}


def preprocess_image(image: Image.Image, model_dir: Path) -> dict:
    """
    Entry point called by UnifiedInference when AutoProcessor is unavailable.
    Returns numpy arrays ready for the SmolVLM2 vision encoder.
    """
    proc = SmolVLMImageProcessorNumpy(model_dir)
    return proc(image)
