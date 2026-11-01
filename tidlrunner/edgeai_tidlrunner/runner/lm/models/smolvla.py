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
Pure NumPy image preprocessor for SmolVLA.

Reproduces the image preprocessing done outside the ONNX graphs by
edgeai-modeloptimization .../export/direct/smolvla/onnxrt_inference.py
(build_pixel_values / resize_with_pad) and edgeai-lm-benchmark
ti_vla_benchmark/servers/smolvla_onnx.py (_preprocess_image):

  1. uint8 HWC [0, 255] -> float CHW [0, 1]
  2. resize-with-pad: bilinear resize keeping aspect ratio so that the image fits
     (width, height); zero padding on the LEFT and TOP
  3. scale [0, 1] -> [-1, 1]     (no mean/std normalization)
  4. stack cameras -> pixel_values [1, num_cameras, 3, height, width]

Target size and camera order are read from the checkpoint's LeRobot config.json:
  resize_imgs_with_padding : [width, height]
  input_features           : camera order = keys whose "type" is "VISUAL"

Tokenization (padding="max_length", trailing "\\n") and the proprioceptive state are
not image preprocessing and are not handled here.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Sequence, Union
from PIL import Image


def _to_chw_float(image: Union[Image.Image, np.ndarray]) -> np.ndarray:
    """PIL image or HWC uint8 array -> float32 CHW in [0, 1]."""
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
    return np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32) / 255.0


def _bilinear_resize(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinear resize of a CHW array, equal to torch F.interpolate(mode="bilinear",
    align_corners=False) (half-pixel centers, no antialiasing)."""
    _, in_h, in_w = img.shape

    def _axis(out_n: int, in_n: int):
        src = np.clip((np.arange(out_n, dtype=np.float32) + 0.5) * (in_n / out_n) - 0.5, 0, None)
        lo = np.minimum(src.astype(np.int64), in_n - 1)
        hi = np.minimum(lo + 1, in_n - 1)
        return lo, hi, (src - lo).astype(np.float32)

    y0, y1, wy = _axis(out_h, in_h)
    x0, x1, wx = _axis(out_w, in_w)
    top = img[:, y0][:, :, x0] * (1 - wx) + img[:, y0][:, :, x1] * wx
    bot = img[:, y1][:, :, x0] * (1 - wx) + img[:, y1][:, :, x1] * wx
    return (top * (1 - wy)[None, :, None] + bot * wy[None, :, None]).astype(np.float32)


def resize_with_pad(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize a CHW image to fit (height, width) without distortion; zero-pad left/top."""
    _, cur_h, cur_w = img.shape
    if cur_h == height and cur_w == width:
        return img
    ratio = max(cur_w / width, cur_h / height)
    resized = _bilinear_resize(img, int(cur_h / ratio), int(cur_w / ratio))
    pad_h = max(0, height - resized.shape[1])
    pad_w = max(0, width - resized.shape[2])
    return np.pad(resized, ((0, 0), (pad_h, 0), (pad_w, 0)), constant_values=0.0)


class SmolVLAImageProcessorNumpy:
    """Multi-camera SmolVLA image processor driven by the checkpoint's config.json."""

    def __init__(self, model_dir: Path):
        cfg_path = Path(model_dir) / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"SmolVLA preprocessing needs the checkpoint config.json (resize_imgs_with_padding, "
                f"input_features); not found: {cfg_path}"
            )
        with open(cfg_path) as f:
            cfg = json.load(f)
        # SmolVLA stores the target size as (width, height)
        self.width, self.height = cfg["resize_imgs_with_padding"]
        self.image_keys: List[str] = [
            k for k, v in cfg["input_features"].items() if v["type"] == "VISUAL"
        ]

    def __call__(
        self,
        images: Union[Dict[str, Union[Image.Image, np.ndarray]], Sequence[Union[Image.Image, np.ndarray]]],
        return_tensors: str = "np",
    ) -> Dict[str, np.ndarray]:
        """
        Args:
            images: dict {camera_key: image} (looked up in config.json order), or a
                    sequence already in camera order. Images are PIL or HWC uint8 arrays.
        Returns:
            {"pixel_values": float32 [1, num_cameras, 3, height, width]} in [-1, 1]
        """
        if isinstance(images, dict):
            missing = [k for k in self.image_keys if k not in images]
            if missing:
                raise KeyError(f"Missing camera image(s) {missing}; model expects {self.image_keys}")
            images = [images[k] for k in self.image_keys]
        elif len(images) != len(self.image_keys):
            raise ValueError(f"Got {len(images)} images; model expects {len(self.image_keys)} "
                             f"({self.image_keys})")
        cams = [resize_with_pad(_to_chw_float(im), self.height, self.width) * 2.0 - 1.0 for im in images]
        return {"pixel_values": np.stack(cams, axis=0)[np.newaxis]}


def preprocess_image(images, model_dir: Path) -> dict:
    """Entry point used by the preprocess-plugin mechanism (see smolvlm.py).
    `images` is a {camera_key: image} dict or a list in camera order."""
    return SmolVLAImageProcessorNumpy(model_dir)(images)
