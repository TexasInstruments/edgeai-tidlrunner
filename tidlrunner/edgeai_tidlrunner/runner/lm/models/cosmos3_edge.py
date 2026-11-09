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
Pure NumPy pre/post-processing and sampler for Cosmos3-Edge-Policy (LIBERO).

Reproduces what LeRobot's cosmos3 policy does outside the ONNX graphs (lerobot/policies/cosmos3:
processor_cosmos3.py, modeling_cosmos3.py), for one observation at inference with use_state=False:

  Canvas  per camera: resize to view_size if different (bilinear, antialiased) -> concatenate side by side
          (2 cameras) -> fit into the canvas of the resolution tier (bicubic, antialiased; reflection padding on the
          right / bottom) -> [-1, 1] -> pixel_values [1, 3, 1, canvas_h, canvas_w] for vae_encoder.
          The condition latent is cropped to the content grid (the padding is not part of it).
  Prompt  JSON caption (framing, task, timing, canvas size), wrapped in the tokenizer's chat template, followed by
          the end-of-turn token and <|vision_start|> -> input_ids for text_encoder.
  Sampler UniPC (flow prediction, flow sigmas) as diffusers' UniPCMultistepScheduler configured by LeRobot:
          solver_order 2, bh2, lower_order_final, corrector on. Video and actions each have an own instance.
  Output  q01/q99 un-normalization, then the LIBERO action decoding: rot6d -> rotation matrix (SVD) -> axis-angle,
          gripper (1 open, 0 closed) -> (-1 open, +1 closed). [dpos(3), axis-angle(3), gripper] = 7 values.

Classifier-free guidance (guidance_scale != 1) is not implemented; the LIBERO checkpoint uses 1.0.
Sizes and settings are read from vla_config (see generate_pipeline_config.py::_cosmos3_vla_config); the tokenizer
is the "tokenizer/" folder next to the ONNX files.
"""

import json
import math
import numpy as np
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

from PIL import Image

# Video canvases per resolution tier and aspect ratio, (width, height) (LeRobot VIDEO_CANVAS_SIZES).
VIDEO_CANVAS_SIZES = {
    "256": {"1,1": (256, 256), "4,3": (320, 256), "3,4": (256, 320), "16,9": (320, 192), "9,16": (192, 320)},
    "480": {"1,1": (640, 640), "4,3": (736, 544), "3,4": (544, 736), "16,9": (832, 480), "9,16": (480, 832),
            "2,3": (512, 768)},
    "720": {"1,1": (960, 960), "4,3": (1104, 832), "3,4": (832, 1104), "16,9": (1280, 720), "9,16": (720, 1280)},
}
RESOLUTION_TIER_LIMITS = (("256", 256), ("480", 640), ("720", 960))
CONCAT_VIEW_TEMPLATE = "This video contains concatenated views from multiple camera perspectives."
START_OF_GENERATION = "<|vision_start|>"


# ---------------------------------------------------------------------------
# Canvas
# ---------------------------------------------------------------------------

def _to_uint8_hwc(img: Any) -> np.ndarray:
    return np.asarray(img.convert("RGB") if isinstance(img, Image.Image) else img, dtype=np.uint8)


def _resize(img: np.ndarray, height: int, width: int, resample: int) -> np.ndarray:
    """Antialiased resize of a uint8 HWC image (PIL scales its filter support when shrinking, like torch antialias)."""
    return np.asarray(Image.fromarray(img).resize((width, height), resample))


def _bicubic_weights(in_size: int, out_size: int, a: float = -0.5) -> np.ndarray:
    """[out, in] weights of torch's antialiased bicubic interpolate (align_corners=False); the antialiased path uses a = -0.5 like PIL (not the -0.75 of plain bicubic)."""
    scale = in_size / out_size
    support, invscale = 2.0 * scale, 1.0 / scale
    weights = np.zeros((out_size, in_size))
    for i in range(out_size):
        center = scale * (i + 0.5)
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size)
        x = np.abs((np.arange(xmin, xmax) - center + 0.5) * invscale)
        w = np.where(x < 1.0, ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0,
                     np.where(x < 2.0, (((x - 5.0) * x + 8.0) * x - 4.0) * a, 0.0))
        weights[i, xmin:xmax] = w / w.sum()
    return weights


def _bicubic_resize(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """torch.nn.functional.interpolate(mode="bicubic", antialias=True) on a uint8 HWC image, clamped and rounded to uint8."""
    out = np.einsum("oh,hwc->owc", _bicubic_weights(img.shape[0], height), img.astype(np.float64))
    out = np.einsum("pw,owc->opc", _bicubic_weights(img.shape[1], width), out)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def canvas_size(height: int, width: int) -> Tuple[int, int]:
    """(height, width) of the canvas of the resolution tier of a height x width frame."""
    shorter = min(height, width)
    tiers = [tier for tier, limit in RESOLUTION_TIER_LIMITS if shorter <= limit]
    if not tiers:
        raise ValueError(f"Unsupported {height}x{width} canvas, the shorter side exceeds {RESOLUTION_TIER_LIMITS[-1][1]}")
    sizes = VIDEO_CANVAS_SIZES[tiers[0]].values()
    w, h = min(sizes, key=lambda s: abs(height / width - s[1] / s[0]))     # the first ratio wins a tie
    return h, w


def fit_canvas(frame: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Fit a uint8 HWC frame into its tier canvas without enlarging it. Returns the canvas and the content (h, w)."""
    height, width = frame.shape[:2]
    canvas_h, canvas_w = canvas_size(height, width)
    scale = min(canvas_w / width, canvas_h / height, 1.0)
    content_h, content_w = int(scale * height + 0.5), int(scale * width + 0.5)
    if (content_h, content_w) != (height, width):
        frame = _bicubic_resize(frame, content_h, content_w)
    pad_right, pad_bottom = canvas_w - content_w, canvas_h - content_h
    if pad_right or pad_bottom:
        mode = "edge" if pad_right >= content_w or pad_bottom >= content_h else "reflect"
        frame = np.pad(frame, ((0, pad_bottom), (0, pad_right), (0, 0)), mode=mode)
    return frame, (content_h, content_w)


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

def make_caption(task: str, canvas_h: int, canvas_w: int, view_description: str, fps: float, chunk_size: int) -> str:
    """JSON prompt of a task (no idle frames, no state action); empty for an empty task."""
    task = task.strip()
    if not task:
        return ""
    if not task.endswith((".", "!", "?")):
        task = f"{task}."
    duration = (chunk_size + 1) / fps
    rounded = round(duration)
    ratios = [r for sizes in VIDEO_CANVAS_SIZES.values() for r, s in sizes.items() if s == (canvas_w, canvas_h)]
    divisor = math.gcd(canvas_w, canvas_h)
    framing = " ".join(t for t in (CONCAT_VIEW_TEMPLATE, view_description.strip()) if t)
    return json.dumps({
        "cinematography": {"framing": framing},
        "actions": [{"time": f"0:00-{rounded // 60}:{rounded % 60:02d}",
                     "description": task,
                     "idle_frame": f"0 out of {chunk_size}."}],
        "duration": f"{int(duration)}s",
        "fps": float(int(fps)),
        "resolution": {"H": canvas_h, "W": canvas_w},
        "aspect_ratio": ratios[0] if ratios else f"{canvas_w // divisor},{canvas_h // divisor}",
    })


# ---------------------------------------------------------------------------
# UniPC sampler
# ---------------------------------------------------------------------------

class UniPCFlowScheduler:
    """
    NumPy port of diffusers' UniPCMultistepScheduler for the settings LeRobot uses: prediction_type
    "flow_prediction", use_flow_sigmas, flow_shift 1, solver_order 2, solver_type "bh2", predict_x0,
    lower_order_final, corrector enabled, final sigma 0. The noise levels are given by LeRobot's make_scheduler:
    linspace(float32(1 - 1/T), 0, steps + 1)[:-1], shifted by `shift`.

    `timesteps` (int64, sigma * T truncated as diffusers does) are what the network is conditioned on;
    `step` is called once per timestep, in order.
    """

    ORDER = 2

    def __init__(self, num_steps: int, shift: float, num_train_timesteps: int = 1000):
        sigma_max = float(np.float32(1.0 - 1.0 / num_train_timesteps))
        sigmas = np.linspace(sigma_max, 0.0, num_steps + 1)[:-1]
        sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
        self.timesteps = (sigmas * num_train_timesteps).astype(np.int64)
        self.sigmas = np.concatenate([sigmas, [0.0]]).astype(np.float32).astype(np.float64)
        self.step_index = 0
        self.lower_order_nums = 0
        self.this_order = 0
        self.model_outputs = [None] * self.ORDER
        self.last_sample = None

    @staticmethod
    def _lambda(sigma: float) -> float:
        with np.errstate(divide="ignore"):
            return float(np.log(1.0 - sigma) - np.log(sigma))         # +inf at sigma = 0

    def _coefficients(self, rks, h, order):
        """(B_h, h_phi_1, R, b) of the B(h) solver with predict_x0."""
        hh = -h
        h_phi_1 = np.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1
        B_h = np.expm1(hh)
        factorial_i = 1
        R, b = [], []
        for i in range(1, order + 1):
            R.append(np.power(rks, i - 1))
            b.append(h_phi_k * factorial_i / B_h)
            factorial_i *= i + 1
            h_phi_k = h_phi_k / hh - 1 / factorial_i
        return B_h, h_phi_1, np.stack(R), np.asarray(b)

    def _corrector(self, this_model_output, last_sample, this_sample, order):
        i = self.step_index
        sigma_t, sigma_s0 = self.sigmas[i], self.sigmas[i - 1]
        h = self._lambda(sigma_t) - self._lambda(sigma_s0)
        m0 = self.model_outputs[-1]
        rks, D1s = [], []
        for k in range(1, order):
            lambda_si = self._lambda(self.sigmas[i - (k + 1)])
            rk = (lambda_si - self._lambda(sigma_s0)) / h
            rks.append(rk)
            D1s.append((self.model_outputs[-(k + 1)] - m0) / rk)
        rks.append(1.0)
        B_h, h_phi_1, R, b = self._coefficients(np.asarray(rks), h, order)
        rhos_c = np.array([0.5]) if order == 1 else np.linalg.solve(R, b)
        alpha_t = 1.0 - sigma_t
        x_t_ = sigma_t / sigma_s0 * last_sample - alpha_t * h_phi_1 * m0
        corr_res = sum(r * d for r, d in zip(rhos_c[:-1], D1s)) if D1s else 0
        return x_t_ - alpha_t * B_h * (corr_res + rhos_c[-1] * (this_model_output - m0))

    def _predictor(self, sample, order):
        i = self.step_index
        sigma_t, sigma_s0 = self.sigmas[i + 1], self.sigmas[i]
        h = self._lambda(sigma_t) - self._lambda(sigma_s0)
        m0 = self.model_outputs[-1]
        rks, D1s = [], []
        for k in range(1, order):
            lambda_si = self._lambda(self.sigmas[i - k])
            rk = (lambda_si - self._lambda(sigma_s0)) / h
            rks.append(rk)
            D1s.append((self.model_outputs[-(k + 1)] - m0) / rk)
        rks.append(1.0)
        B_h, h_phi_1, _, _ = self._coefficients(np.asarray(rks), h, order)
        alpha_t = 1.0 - sigma_t
        x_t_ = sigma_t / sigma_s0 * sample - alpha_t * h_phi_1 * m0
        pred_res = 0.5 * D1s[0] if D1s else 0          # order 2 uses the fixed weight 0.5
        return x_t_ - alpha_t * B_h * pred_res

    def step(self, velocity: np.ndarray, sample: np.ndarray) -> np.ndarray:
        """One UniPC update: velocity (model output) and sample at timesteps[step_index] -> sample at the next."""
        dtype = sample.dtype
        sample, velocity = sample.astype(np.float64), velocity.astype(np.float64)
        x0 = sample - self.sigmas[self.step_index] * velocity            # flow prediction -> x0
        if self.step_index > 0 and self.last_sample is not None:
            sample = self._corrector(x0, self.last_sample, sample, self.this_order)
        self.model_outputs = self.model_outputs[1:] + [x0]
        order = min(self.ORDER, len(self.timesteps) - self.step_index)     # lower_order_final
        self.this_order = min(order, self.lower_order_nums + 1)            # warmup
        self.last_sample = sample
        prev = self._predictor(sample, self.this_order)
        self.lower_order_nums = min(self.lower_order_nums + 1, self.ORDER)
        self.step_index += 1
        return prev.astype(dtype)


# ---------------------------------------------------------------------------
# Action decoding
# ---------------------------------------------------------------------------

def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """Nearest rotation matrices [..., 3, 3] of rot6d [..., 6]: the cross product completes the columns, SVD projects onto SO(3)."""
    first, second = rot6d[..., :3].astype(np.float64), rot6d[..., 3:6].astype(np.float64)
    matrix = np.stack([first, second, np.cross(first, second)], axis=-1)      # columns
    u, _, vh = np.linalg.svd(matrix)
    reflection = np.linalg.det(u @ vh) < 0
    u = np.where(reflection[..., None, None], u * np.array([1.0, 1.0, -1.0]), u)
    return u @ vh


def matrix_to_axis_angle(m: np.ndarray) -> np.ndarray:
    """Axis-angle vectors [..., 3] of rotation matrices [..., 3, 3] (angles below pi)."""
    skew = np.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1)
    sin_angle = np.linalg.norm(skew, axis=-1) / 2
    cos_angle = (np.trace(m, axis1=-2, axis2=-1) - 1) / 2
    angle = np.arctan2(sin_angle, cos_angle)
    scale = np.where(sin_angle > 1e-8, angle / np.maximum(sin_angle, 1e-8), 1.0)
    return skew * scale[..., None] / 2


# ---------------------------------------------------------------------------
# Pre / post-processor
# ---------------------------------------------------------------------------

class Cosmos3EdgePreprocessor:
    """Observation (images, task) -> vae_encoder / text_encoder inputs; model output -> LIBERO action chunk."""

    def __init__(self, model_dir: Path, vla_config: Dict[str, Any]):
        from transformers import AutoTokenizer
        from safetensors.numpy import load_file
        if vla_config["guidance_scale"] != 1.0:
            raise NotImplementedError("Cosmos3 classifier-free guidance (guidance_scale != 1) is not implemented")
        self.cfg = vla_config
        self.tokenizer = AutoTokenizer.from_pretrained(str(Path(model_dir) / vla_config["tokenizer_name"]))
        if self.tokenizer.convert_tokens_to_ids(START_OF_GENERATION) == self.tokenizer.unk_token_id:
            raise ValueError(f"The tokenizer has no {START_OF_GENERATION} token")
        stats = load_file(str(Path(model_dir) / vla_config["action_stats_file"]))
        self.q01 = stats["action.q01"].astype(np.float64)
        self.q99 = stats["action.q99"].astype(np.float64)

    def canvas(self, images: Sequence[Any]) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Camera images (HWC uint8 / PIL, one per image_keys entry) -> uint8 canvas HWC and its content (h, w)."""
        if len(images) != len(self.cfg["image_keys"]):
            raise ValueError(f"Got {len(images)} images; model has cameras {self.cfg['image_keys']}")
        if len(images) > 2:
            raise NotImplementedError("Cosmos3 canvas is implemented for one or two cameras")
        h, w = self.cfg["image_height"], self.cfg["image_width"]
        views = [_to_uint8_hwc(im) for im in images]
        views = [v if v.shape[:2] == (h, w) else _resize(v, h, w, Image.BILINEAR) for v in views]
        return fit_canvas(np.concatenate(views, axis=1))

    def tokenize(self, prompt: str) -> np.ndarray:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        text += self.tokenizer.eos_token + START_OF_GENERATION
        return self.tokenizer(text, add_special_tokens=False, return_tensors="np")["input_ids"].astype(np.int64)

    def __call__(self, images: Sequence[Any], task: str) -> Dict[str, Any]:
        """
        Returns:
            pixel_values [1, 3, 1, canvas_h, canvas_w] float32 in [-1, 1] (vae_encoder input)
            latent_hw    (h, w) of the content latent grid; crop cond_latent[..., :h, :w]
            latent_frames number of latent frames of the clip (1 condition + generated)
            input_ids    [1, n_text] int64 (text_encoder input)
        """
        canvas, (content_h, content_w) = self.canvas(images)
        cfg = self.cfg
        prompt = make_caption(task, canvas.shape[0], canvas.shape[1], cfg["view_description"], cfg["fps"],
                              cfg["chunk_size"])
        pixel_values = (canvas.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None, :, None]
        return {
            "pixel_values":  np.ascontiguousarray(pixel_values),
            "latent_hw":     (content_h // cfg["spatial_compression"], content_w // cfg["spatial_compression"]),
            "latent_frames": 1 + cfg["chunk_size"] // cfg["temporal_compression"],
            "input_ids":     self.tokenize(prompt),
        }

    def postprocess_actions(self, actions: np.ndarray) -> np.ndarray:
        """Sampled actions [chunk, >= original_action_dim] (normalized) -> LIBERO command [chunk, 7]."""
        a = actions[:, :self.cfg["original_action_dim"]].astype(np.float64)
        denom = self.q99 - self.q01
        denom = np.where(denom == 0, 1e-8, denom)
        a = (a + 1.0) * denom / 2.0 + self.q01
        axis_angle = matrix_to_axis_angle(rot6d_to_matrix(a[:, 3:9]))
        gripper = np.clip(1.0 - 2.0 * a[:, 9:], -1.0, 1.0)
        return np.concatenate([a[:, :3], axis_angle, gripper], axis=-1).astype(np.float32)


def preprocess_image(images, model_dir: Path) -> dict:
    """Entry point required by the preprocess-plugin loader; Cosmos3 needs the task too: use Cosmos3EdgePreprocessor."""
    raise NotImplementedError("Cosmos3 preprocessing needs the task: use Cosmos3EdgePreprocessor")
