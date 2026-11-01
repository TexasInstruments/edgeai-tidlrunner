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
Pure NumPy preprocessing for Pi0.5.

Reproduces the processing done outside the ONNX graphs by
edgeai-modeloptimization .../export/direct/pi05/onnxrt_inference.py
(build_pixel_values / resize_with_pad / format_prompt) and LeRobot's PI05Policy:

  Images
    1. uint8 HWC [0, 255] -> float CHW [0, 1]
    2. resize-with-pad: bilinear resize keeping aspect ratio to fit (height, width); the border is
       split evenly on all sides and filled with -1 (applied BEFORE the [-1, 1] scaling, exactly as
       LeRobot does, so padding ends up at -3; a no-op for square inputs such as LIBERO's 256x256)
    3. scale [0, 1] -> [-1, 1]
    4. cameras the checkpoint declares but the caller does not supply (e.g. empty_camera_0) are
       filled with -1; language_preprocessing.onnx masks them out
    5. stack -> pixel_values [1, num_cameras, 3, height, width]

  Prompt
    "Task: <task>, State: <bin> <bin> ...;\\nAction: " where the bins are the output of
    state_normalizer.onnx (see format_prompt).

Target size and camera order are read from the checkpoint's LeRobot config.json:
  image_resolution : [height, width]
  input_features   : camera order = keys whose "type" is "VISUAL" (including empty cameras)

Tokenization itself and the state normalization are not handled here.
"""

import importlib.util
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Sequence, Union
from PIL import Image

# Reuse the bilinear resize / uint8 -> CHW float helpers of the SmolVLA preprocessor
# (models/ is not a package; plugins are loaded by file path).
_spec = importlib.util.spec_from_file_location("models.smolvla", Path(__file__).with_name("smolvla.py"))
_smolvla = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_smolvla)
_to_chw_float = _smolvla._to_chw_float
_bilinear_resize = _smolvla._bilinear_resize


def resize_with_pad(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize a CHW image to fit (height, width) without distortion; pad evenly on all sides with -1."""
    _, cur_h, cur_w = img.shape
    if cur_h == height and cur_w == width:
        return img
    ratio = max(cur_w / width, cur_h / height)
    resized = np.clip(_bilinear_resize(img, int(cur_h / ratio), int(cur_w / ratio)), -1.0, 1.0)
    pad_h0, rem_h = divmod(height - resized.shape[1], 2)
    pad_w0, rem_w = divmod(width - resized.shape[2], 2)
    return np.pad(resized, ((0, 0), (pad_h0, pad_h0 + rem_h), (pad_w0, pad_w0 + rem_w)), constant_values=-1.0)


def format_prompt(task: str, discretized_state: Sequence[int]) -> str:
    """Pi0.5 prompt: the task and the discretized state (LeRobot's Pi05PrepareStateTokenizerProcessorStep)."""
    cleaned_text = task.strip().replace("_", " ").replace("\n", " ")
    state_str = " ".join(str(int(v)) for v in discretized_state)
    return f"Task: {cleaned_text}, State: {state_str};\nAction: "


class Pi05ImageProcessorNumpy:
    """Multi-camera Pi0.5 image processor driven by the checkpoint's config.json."""

    def __init__(self, model_dir: Path):
        cfg_path = Path(model_dir) / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"Pi0.5 preprocessing needs the checkpoint config.json (image_resolution, "
                f"input_features); not found: {cfg_path}"
            )
        with open(cfg_path) as f:
            cfg = json.load(f)
        self.height, self.width = cfg["image_resolution"]
        self.image_keys: List[str] = [k for k, v in cfg["input_features"].items() if v["type"] == "VISUAL"]

    def __call__(
        self,
        images: Union[Dict[str, Union[Image.Image, np.ndarray]], Sequence[Union[Image.Image, np.ndarray]]],
        return_tensors: str = "np",
    ) -> Dict[str, np.ndarray]:
        """
        Args:
            images: dict {camera_key: image}, or a sequence in camera order (config.json order). Cameras
                    that are not supplied are filled with -1. Images are PIL or HWC uint8 arrays.
        Returns:
            {"pixel_values": float32 [1, num_cameras, 3, height, width]} in [-1, 1]
        """
        if isinstance(images, dict):
            unknown = [k for k in images if k not in self.image_keys]
            if unknown:
                raise KeyError(f"Unknown camera image(s) {unknown}; model expects {self.image_keys}")
            supplied = [images.get(k) for k in self.image_keys]
        else:
            if len(images) > len(self.image_keys):
                raise ValueError(f"Got {len(images)} images; model has {len(self.image_keys)} cameras "
                                 f"({self.image_keys})")
            supplied = list(images) + [None] * (len(self.image_keys) - len(images))
        if all(im is None for im in supplied):
            raise ValueError("At least one camera image is required")

        cams = [None if im is None else resize_with_pad(_to_chw_float(im), self.height, self.width) * 2.0 - 1.0
                for im in supplied]
        blank = next(c for c in cams if c is not None)
        cams = [np.full_like(blank, -1.0) if c is None else c for c in cams]
        return {"pixel_values": np.stack(cams, axis=0)[np.newaxis]}


def preprocess_image(images, model_dir: Path) -> dict:
    """Entry point used by the preprocess-plugin mechanism (see smolvla.py)."""
    return Pi05ImageProcessorNumpy(model_dir)(images)
