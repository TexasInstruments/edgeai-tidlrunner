"""
ONNX session management for the lmms-eval ONNX VLM backend.

Provides ``OnnxModelSessions``: loads vision.onnx, embedding.onnx, model.onnx
and auto-detects KV-cache I/O name patterns and position_ids shape from ONNX
metadata so the generation loop can be model-agnostic.

Image preprocessing is handled by model-specific processors in
``ti_vlm_benchmark/processors/``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from loguru import logger

try:
    import onnxruntime as ort
except ImportError as e:
    raise ImportError(
        "onnxruntime is required for the ONNX VLM backend.\n"
        "Install with: pip install onnxruntime  (CPU)\n"
        "          or: pip install onnxruntime-gpu  (GPU)"
    ) from e


# ---------------------------------------------------------------------------
# ONNX session loader
# ---------------------------------------------------------------------------

# Search order for each component (first match wins)
_VISION_NAMES = ["vision", "vision_encoder", "image_encoder", "visual_encoder"]
_EMBEDDING_NAMES = ["embedding", "embed_tokens", "text_embeddings", "embeddings"]
_DECODER_NAMES = [
    "model",
    "model-fp8",
    "model-fp8-full",
    "model-fp8-no_lmhead",
    "model-fp8_no_lmhead",
    "model_nvfp4",
    "decoder",
    "decoder_model",
    "decoder_model_merged",
    "language_model",
]


def _find_onnx_file(model_dir: Path, candidates: List[str]) -> Optional[Path]:
    """Return the first existing .onnx file matching any candidate base name."""
    for name in candidates:
        p = model_dir / f"{name}.onnx"
        if p.exists():
            return p
    return None


def _load_session(path: Path, providers: List[str]) -> ort.InferenceSession:
    """Load an ONNX InferenceSession with external-data support."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    # Resolve to absolute path so ORT can find .onnx.data sidecar files
    return ort.InferenceSession(str(path.resolve()), sess_options=opts, providers=providers)


def _build_providers(execution_provider: str, device_id: int = 0) -> List[str]:
    """Build ORT provider list with CPU fallback."""
    available = ort.get_available_providers()
    if execution_provider == "CUDAExecutionProvider":
        if "CUDAExecutionProvider" in available:
            return [("CUDAExecutionProvider", {"device_id": device_id}), "CPUExecutionProvider"]
        logger.warning(
            f"CUDAExecutionProvider requested but not available. "
            f"Available providers: {available}. Falling back to CPUExecutionProvider."
        )
    elif execution_provider == "TensorrtExecutionProvider":
        if "TensorrtExecutionProvider" in available:
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        logger.warning(
            f"TensorrtExecutionProvider requested but not available. "
            f"Available providers: {available}. Falling back to CPUExecutionProvider."
        )
    elif execution_provider != "CPUExecutionProvider":
        logger.warning(
            f"Unknown execution_provider '{execution_provider}'. "
            f"Available providers: {available}. Falling back to CPUExecutionProvider."
        )
    return ["CPUExecutionProvider"]


class OnnxModelSessions:
    """Loads and holds the three ONNX InferenceSessions for a VLM export.

    Reads ``genai_config.json`` (if present) to discover filenames and I/O
    names.  Falls back to scanning the directory for standard file names.
    Auto-detects KV-cache name patterns and ``position_ids`` shape from ONNX
    metadata so the generation loop can be model-agnostic.

    Attributes
    ----------
    vision_session : ort.InferenceSession
    embedding_session : ort.InferenceSession
    decoder_session : ort.InferenceSession
    genai_config : dict
        Raw parsed ``genai_config.json`` (empty dict if absent).
    num_layers : int
        Number of transformer decoder layers (= number of KV-cache pairs).
    num_kv_heads : int
        Number of key/value attention heads (GQA).
    head_size : int
        Per-head dimension.
    kv_input_key_pattern : str
        Pattern for past KV key inputs, e.g. ``"past_key_values.{i}.key"``.
    kv_input_value_pattern : str
    kv_output_key_pattern : str
        Pattern for present KV key outputs, e.g. ``"present.{i}.key"``.
    kv_output_value_pattern : str
    position_ids_shape : str
        One of ``"2d"``, ``"batch_first_3d"``, ``"sections_first_3d"``.
    """

    def __init__(
        self,
        model_dir: str,
        execution_provider: str = "CPUExecutionProvider",
        device_id: int = 0,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.providers = _build_providers(execution_provider, device_id)

        self.genai_config: dict = self._load_genai_config()

        logger.info(f"Loading ONNX sessions from {self.model_dir} with {self.providers[0]}")

        self.vision_session = self._load_component("vision", _VISION_NAMES, required=False)
        self.embedding_session = self._load_component("embedding", _EMBEDDING_NAMES, required=True)
        self.decoder_session = self._load_component("decoder", _DECODER_NAMES, required=True)

        # Read model hyperparams from genai_config (with sensible defaults)
        dec_cfg = self.genai_config.get("model", {}).get("decoder", {})
        self.num_layers: int = dec_cfg.get("num_hidden_layers", self._detect_num_layers())
        self.num_kv_heads: int = dec_cfg.get("num_key_value_heads", 8)
        self.head_size: int = dec_cfg.get("head_size", 128)

        # Auto-detect KV-cache and position_ids patterns from ONNX metadata
        self._detect_kv_patterns()
        self._detect_position_ids_shape()
        self._detect_float_dtype()
        self.max_vision_patches: Optional[int] = self._detect_max_vision_patches()

        logger.info(
            f"Decoder: {self.num_layers} layers, {self.num_kv_heads} KV heads, "
            f"head_size={self.head_size}, position_ids={self.position_ids_shape}, "
            f"float_dtype={self.float_dtype}"
        )
        logger.info(f"KV input:  {self.kv_input_key_pattern}")
        logger.info(f"KV output: {self.kv_output_key_pattern}")
        if self.max_vision_patches is not None:
            logger.info(f"Vision encoder max merged patches: {self.max_vision_patches}")

    # ------------------------------------------------------------------
    # Loading helpers
    # ------------------------------------------------------------------

    def _load_genai_config(self) -> dict:
        p = self.model_dir / "genai_config.json"
        if p.exists():
            with open(p) as f:
                return json.load(f)
        return {}

    def _load_component(
        self, name: str, candidates: List[str], required: bool
    ) -> Optional[ort.InferenceSession]:
        # First try filename from genai_config
        gc_filename = self._genai_config_filename(name)
        if gc_filename:
            path = self.model_dir / gc_filename
            if path.exists():
                logger.info(f"  Loading {name}: {gc_filename}")
                return _load_session(path, self.providers)

        # Fall back to scanning
        path = _find_onnx_file(self.model_dir, candidates)
        if path:
            logger.info(f"  Loading {name}: {path.name}")
            return _load_session(path, self.providers)

        if required:
            raise FileNotFoundError(
                f"Required ONNX component '{name}' not found in {self.model_dir}.\n"
                f"Tried: {[c + '.onnx' for c in candidates]}"
            )
        logger.warning(f"  Optional component '{name}' not found — skipping")
        return None

    def _genai_config_filename(self, component: str) -> Optional[str]:
        """Return filename from genai_config.json for a given component."""
        model_section = self.genai_config.get("model", {})
        mapping = {
            "vision": "vision",
            "embedding": "embedding",
            "decoder": "decoder",
        }
        key = mapping.get(component)
        if key:
            return model_section.get(key, {}).get("filename")
        return None

    # ------------------------------------------------------------------
    # Auto-detection
    # ------------------------------------------------------------------

    def _detect_num_layers(self) -> int:
        """Count KV-cache input pairs to determine number of layers."""
        count = 0
        for inp in self.decoder_session.get_inputs():
            n = inp.name.lower()
            if "past" in n and ".key" in n:
                count += 1
        return count if count > 0 else 28  # default for Qwen3-VL-2B

    def _detect_kv_patterns(self) -> None:
        """Detect KV-cache input/output name patterns from ONNX metadata."""
        # Defaults (Qwen3-VL style)
        self.kv_input_key_pattern = "past_key_values.{i}.key"
        self.kv_input_value_pattern = "past_key_values.{i}.value"
        self.kv_output_key_pattern = "present.{i}.key"
        self.kv_output_value_pattern = "present.{i}.value"

        # Detect input pattern
        for inp in self.decoder_session.get_inputs():
            n = inp.name
            if ".key" in n and ("past" in n or "kv" in n.lower()):
                pattern = re.sub(r"\d+", "{i}", n, count=1)
                self.kv_input_key_pattern = pattern
                self.kv_input_value_pattern = pattern.replace(".key", ".value")
                break

        # Detect output pattern
        for out in self.decoder_session.get_outputs():
            n = out.name
            if ".key" in n and ("present" in n or "past" in n or "kv" in n.lower()):
                pattern = re.sub(r"\d+", "{i}", n, count=1)
                self.kv_output_key_pattern = pattern
                self.kv_output_value_pattern = pattern.replace(".key", ".value")
                break

    def _detect_float_dtype(self) -> None:
        """Detect the floating-point dtype expected by the decoder (float32 or float16)."""
        ort_to_np = {
            "tensor(float)":   np.float32,
            "tensor(float16)": np.float16,
            "tensor(bfloat16)": np.float32,  # numpy has no bfloat16; cast to fp32
        }
        self.float_dtype = np.float32  # default
        for inp in self.decoder_session.get_inputs():
            if inp.type in ("tensor(float)", "tensor(float16)", "tensor(bfloat16)"):
                self.float_dtype = ort_to_np.get(inp.type, np.float32)
                break

    def _detect_position_ids_shape(self) -> None:
        """Detect position_ids tensor shape convention from ONNX metadata.

        Possible values:
          "2d"               — [batch, seq_len]
          "batch_first_3d"   — [batch, 3, seq_len]  (M-RoPE, Qwen3-VL)
          "sections_first_3d"— [3, batch, seq_len]  (M-RoPE alternative)
          "none"             — decoder does not take position_ids
        """
        self.position_ids_shape = "none"
        for inp in self.decoder_session.get_inputs():
            if inp.name == "position_ids":
                rank = len(inp.shape)
                if rank == 2:
                    self.position_ids_shape = "2d"
                elif rank == 3:
                    # If first dim is a fixed integer (not symbolic), it's sections-first
                    if not isinstance(inp.shape[0], str) and inp.shape[0] == 3:
                        self.position_ids_shape = "sections_first_3d"
                    else:
                        self.position_ids_shape = "batch_first_3d"
                break

    def _detect_max_vision_patches(self) -> Optional[int]:
        """Detect the maximum h_grid (= w_grid) the vision encoder supports.

        The Qwen3-VL vision encoder uses bilinear interpolation on a fixed
        positional embedding grid whose size is baked into ``Clip`` node
        constants named ``pos_embed/h_floor/clip_max`` and
        ``pos_embed/w_floor/clip_max``.  Feeding an image whose grid exceeds
        this causes a shape broadcast error in the ``pos_embed/final/Add`` node.

        Returns ``max_h * max_w`` (maximum total unmerged patches), or None.
        The image preprocessor uses this to clamp max_pixels so that
        ``h_grid * w_grid`` never exceeds this value.
        """
        if self.vision_session is None:
            return None
        vision_path = None
        for candidate in _VISION_NAMES:
            p = self.model_dir / f"{candidate}.onnx"
            if p.exists():
                vision_path = p
                break
        if vision_path is None:
            return None
        try:
            import onnx
            import onnx.numpy_helper
            model = onnx.load(str(vision_path), load_external_data=False)
            max_h = max_w = None
            for node in model.graph.node:
                if node.op_type != "Constant":
                    continue
                name = node.name
                if "pos_embed/h_floor/clip_max" in name or "pos_embed/h_ceil/clip_max" in name:
                    for attr in node.attribute:
                        if attr.name == "value":
                            v = int(onnx.numpy_helper.to_array(attr.t))
                            max_h = v if max_h is None else min(max_h, v)
                if "pos_embed/w_floor/clip_max" in name or "pos_embed/w_ceil/clip_max" in name:
                    for attr in node.attribute:
                        if attr.name == "value":
                            v = int(onnx.numpy_helper.to_array(attr.t))
                            max_w = v if max_w is None else min(max_w, v)
            if max_h is not None and max_w is not None:
                return max_h * max_w  # max total unmerged patches
            # Fallback: pos_embed.weight shape
            for init in model.graph.initializer:
                if "pos_embed" in init.name and "weight" in init.name:
                    dims = list(init.dims)
                    if len(dims) == 2 and dims[0] > 0:
                        return int(dims[0])
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # KV-cache helpers
    # ------------------------------------------------------------------

    def init_empty_kv_cache(self) -> Dict[str, np.ndarray]:
        """Return a dict of empty KV-cache arrays for the prefill step.

        Shape: [1, num_kv_heads, 0, head_size] for each layer key and value.
        """
        empty = np.zeros((1, self.num_kv_heads, 0, self.head_size), dtype=self.float_dtype)
        cache: Dict[str, np.ndarray] = {}
        for i in range(self.num_layers):
            cache[self.kv_input_key_pattern.replace("{i}", str(i))] = empty
            cache[self.kv_input_value_pattern.replace("{i}", str(i))] = empty
        return cache

    def extract_kv_cache(self, decoder_outputs: List[np.ndarray]) -> Dict[str, np.ndarray]:
        """Extract present KV tensors from decoder outputs and remap to input names.

        The decoder outputs ``present.{i}.key/value``; we store them under
        ``past_key_values.{i}.key/value`` so the next step can use them directly.
        """
        out_names = [o.name for o in self.decoder_session.get_outputs()]
        cache: Dict[str, np.ndarray] = {}
        for i in range(self.num_layers):
            out_key = self.kv_output_key_pattern.replace("{i}", str(i))
            out_val = self.kv_output_value_pattern.replace("{i}", str(i))
            in_key = self.kv_input_key_pattern.replace("{i}", str(i))
            in_val = self.kv_input_value_pattern.replace("{i}", str(i))

            if out_key in out_names:
                cache[in_key] = decoder_outputs[out_names.index(out_key)]
                cache[in_val] = decoder_outputs[out_names.index(out_val)]
            else:
                # Positional fallback: logits=0, then key/value pairs
                cache[in_key] = decoder_outputs[1 + i * 2]
                cache[in_val] = decoder_outputs[2 + i * 2]
        return cache

