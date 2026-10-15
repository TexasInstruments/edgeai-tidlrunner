#!/usr/bin/env python3
"""
Unified ONNX Runtime Inference Script for LLM / VLM / VLA models.

Reads a pipeline_config.json that describes model components, pipeline
execution order, and decoder export-specific flags.  KV cache structure
and token IDs are derived at runtime from the ONNX decoder and model files.
No model-specific code paths — everything is driven by the config.

Supports:
  - LLM  : single decoder component (input_ids or inputs_embeds)
  - VLM  : vision_encoder + embed_tokens + decoder  (e.g. Qwen3-VL, SmolVLM2)
  - VLA  : above + action_head  (future extension, no code changes needed)

Usage:
  python unified_inference.py -m /path/to/vlm_model_dir -p "Describe this image" -i image.jpg
  python unified_inference.py -m /path/to/llm_model_dir -p "What is 2+2?"
  python unified_inference.py -m /path/to/model_dir --inspect
  python unified_inference.py -m test_model/onnx -p "Describe this image" -i wolf.jpg

Module layout:
  config.py   — ModelZooConfig      (pipeline_config.json loading + runtime patching)
  loader.py   — OnnxComponentLoader (ONNX session creation with provider fallback)
  utils.py    — PromptFormatter, KVCacheManager, PositionIDsBuilder, TokenSampler
  unified_inference.py — UnifiedInference (orchestrates the above) + CLI
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    from transformers import AutoProcessor, AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

from .config import ModelZooConfig
from .loader import OnnxComponentLoader
from .utils import PromptFormatter, KVCacheManager, PositionIDsBuilder, TokenSampler, ImagePreprocessor


# ---------------------------------------------------------------------------
# UnifiedInference — orchestrates config, loader, and utils
# ---------------------------------------------------------------------------

class UnifiedInference:
    """
    Unified inference engine for LLM / VLM / VLA ONNX models.
    All behaviour is driven by infer_config.json — no model-specific code.
    """

    def __init__(self, config_path: str, verbose: bool = False):
        self.verbose = verbose
        self.cfg = ModelZooConfig(config_path)

        # 1. Load all ONNX component sessions
        self.sessions = OnnxComponentLoader(self.cfg, verbose).load_all()

        # 2. Introspect decoder I/O to know which inputs it expects
        self._introspect_decoder()

        # 3. Load per-model preprocessor plugin (NumPy fallback for VLM image prep)
        self._preprocess_plugin = self._load_preprocess_plugin(self.cfg)
        if self._preprocess_plugin:
            _pp_name = self.cfg.components.get("vision_encoder", {}).get("preprocessor", "")
            print(f"[Preprocess] loaded blocks/preprocess/{_pp_name}.py ✓")

        # 4. Load HF tokenizer (+ AutoProcessor for VLMs), then fill in
        #    eos/image token IDs from model config files if absent from pipeline_config.
        self._load_tokenizer_processor()
        self.cfg.patch_token_ids_from_files()

        # 5. Load safetensors embedding weight (EdgeLLM models store embed_tokens as .safetensors)
        self._embed_weight: Optional[np.ndarray] = None
        self._load_embed_weight()

        # 6. Wrap processor + plugin in a single ImagePreprocessor (VLM only)
        self.image_preprocessor = ImagePreprocessor(self.processor, self._preprocess_plugin)

        # 7. Instantiate inference utilities
        self.kv_manager  = KVCacheManager(self.cfg)
        self.pos_builder = PositionIDsBuilder(self.cfg)
        self.sampler     = TokenSampler(self.cfg)
        self.formatter   = PromptFormatter(self.cfg, self.tokenizer, verbose)

    # ------------------------------------------------------------------ setup

    @staticmethod
    def _load_preprocess_plugin(cfg: ModelZooConfig):
        """
        Load the named preprocessor from the shared blocks/preprocess/ directory.

        The name is read from infer_config.json: vision_encoder.preprocessor.
        The module must expose:
            preprocess_image(image: PIL.Image, model_dir: Path) -> dict[str, np.ndarray]

        Returns the loaded module, or None if no preprocessor is configured.
        """
        name = cfg.components.get("vision_encoder", {}).get("preprocessor")
        if not name:
            return None
        # unified_inference.py lives in lmdemo_/; blocks/preprocess/ is three levels up:
        # lmdemo_/ → pipelines/ → lm/ → blocks/preprocess/
        preprocess_dir = Path(__file__).parent.parent.parent / "blocks" / "preprocess"
        plugin_path = preprocess_dir / f"{name}.py"
        if not plugin_path.exists():
            print(f"[Preprocess] WARNING: blocks/preprocess/{name}.py not found — "
                  f"image preprocessing will fall back to AutoProcessor only")
            return None
        import importlib.util
        spec = importlib.util.spec_from_file_location(f"blocks.preprocess.{name}", plugin_path)
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "preprocess_image"):
            print(f"[Preprocess] WARNING: blocks/preprocess/{name}.py has no preprocess_image() — ignoring")
            return None
        return mod

    def _introspect_decoder(self):
        """
        Read decoder ONNX metadata: input/output names, decoder flags, and
        KV cache structure (num_layers, num_kv_heads, head_dim, dtype, patterns).

        KV values are derived from ONNX output shapes and patched into
        ModelZooConfig via patch_from_onnx() so the rest of the inference
        pipeline can read them from cfg as usual.
        """
        decoder = self.sessions.get("decoder")
        if decoder is None:
            raise RuntimeError("Decoder component not loaded — cannot run inference")

        self._decoder_input_names  = [i.name for i in decoder.get_inputs()]
        self._decoder_output_names = [o.name for o in decoder.get_outputs()]

        ins = set(self._decoder_input_names)
        self._uses_embeds      = "inputs_embeds"  in ins
        self._uses_input_ids   = "input_ids"      in ins
        self._needs_attn_mask  = "attention_mask" in ins
        self._needs_pos_ids    = "position_ids"   in ins
        self._uses_seqlens_k   = self.cfg.attention_scheme == "seqlens_k" or "seqlens_k" in ins
        self._needs_last_token = self.cfg.logits_selection == "last_token_gather" or "last_token_ids" in ins
        self._needs_rope_cache = "rope_cos_cache" in ins

        self._rope_cos: Optional[np.ndarray] = None
        self._rope_sin: Optional[np.ndarray] = None
        if self._needs_rope_cache:
            self._rope_cos, self._rope_sin = self._build_rope_cache()

        # ── Derive KV cache structure from ONNX output shapes ────────────────
        # Match output names like: present.0.key  present.0.value  kv.0.key …
        _ort_to_np_dtype = {
            "tensor(float)":   "float32",
            "tensor(float16)": "float16",
            "tensor(half)":    "float16",
        }
        kv_key_outs = sorted(
            [o for o in decoder.get_outputs()
             if re.search(r"(present|kv).*key", o.name, re.IGNORECASE)],
            key=lambda o: o.name,
        )
        kv_key_ins = sorted(
            [i for i in decoder.get_inputs()
             if re.search(r"past.*key", i.name, re.IGNORECASE)],
            key=lambda i: i.name,
        )

        if kv_key_outs:
            first        = kv_key_outs[0]
            shape        = first.shape    # [batch, num_kv_heads, seq, head_dim]
            num_kv_heads = int(shape[1]) if (len(shape) > 1 and isinstance(shape[1], int)) else 8
            head_dim     = int(shape[3]) if (len(shape) > 3 and isinstance(shape[3], int)) else 128
            kv_dtype     = _ort_to_np_dtype.get(first.type, "float32")
            out_key_pat  = re.sub(r"\d+", "{i}", first.name)
            out_val_pat  = re.sub(r"\.key$", ".value", out_key_pat)
            num_layers   = len(kv_key_outs)

            in_key_pat = (re.sub(r"\d+", "{i}", kv_key_ins[0].name)
                          if kv_key_ins else "past_key_values.{i}.key")
            in_val_pat = re.sub(r"\.key$", ".value", in_key_pat)

            self.cfg.patch_from_onnx(
                num_layers=num_layers, num_kv_heads=num_kv_heads,
                head_dim=head_dim, kv_dtype=kv_dtype,
                in_key_pat=in_key_pat, in_val_pat=in_val_pat,
                out_key_pat=out_key_pat, out_val_pat=out_val_pat,
            )
            print(f"[KVCache] layers={num_layers}  kv_heads={num_kv_heads}"
                  f"  head_dim={head_dim}  dtype={kv_dtype}")

        if self.verbose:
            print(f"[Decoder] inputs:  {self._decoder_input_names}")
            print(f"[Decoder] outputs: {self._decoder_output_names}")
            print(f"  uses_embeds={self._uses_embeds}  needs_attn_mask={self._needs_attn_mask}"
                  f"  needs_pos_ids={self._needs_pos_ids}  uses_seqlens_k={self._uses_seqlens_k}"
                  f"  needs_last_token={self._needs_last_token}"
                  f"  needs_rope_cache={self._needs_rope_cache}")

    def _build_rope_cache(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute RoPE cos/sin tables from config. Returns (cos, sin) float16."""
        cfg_path = self.cfg.tokenizer_dir / "config.json"
        rope_theta, max_pos, head_dim = 10000.0, 4096, self.cfg.head_dim
        if cfg_path.exists():
            with open(cfg_path) as f:
                mcfg = json.load(f)
            rope_theta = mcfg.get("rope_theta", rope_theta)
            max_pos    = mcfg.get("max_position_embeddings", max_pos)
        inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
        freqs = np.outer(np.arange(max_pos, dtype=np.float64), inv_freq)
        return np.cos(freqs).astype(np.float16), np.sin(freqs).astype(np.float16)

    @staticmethod
    def _patch_transformers_special_tokens():
        """Patch transformers to tolerate extra_special_tokens stored as a list."""
        try:
            from transformers.tokenization_utils_base import PreTrainedTokenizerBase
            orig = PreTrainedTokenizerBase._set_model_specific_special_tokens

            def _safe(self_tok, special_tokens):
                if not isinstance(special_tokens, list):
                    orig(self_tok, special_tokens)

            PreTrainedTokenizerBase._set_model_specific_special_tokens = _safe
            return orig, True
        except Exception:
            return None, False

    def _load_tokenizer_processor(self):
        if not HAS_TRANSFORMERS:
            raise RuntimeError("transformers is required. Install: pip install transformers")
        model_dir = str(self.cfg.tokenizer_dir)
        orig_method, was_patched = self._patch_transformers_special_tokens()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.processor = None
            if "vision_encoder" in self.sessions:
                try:
                    self.processor = AutoProcessor.from_pretrained(model_dir)
                    print("[Processor] loaded AutoProcessor ✓")
                except Exception as e:
                    print(f"[Processor] AutoProcessor not available: {e}")
                    if self._preprocess_plugin is not None:
                        print("[Processor] will use preprocess plugin as fallback ✓")
                    else:
                        print("[Processor] WARNING: no preprocessor configured — "
                              "image preprocessing will fail")
        finally:
            if was_patched:
                from transformers.tokenization_utils_base import PreTrainedTokenizerBase
                PreTrainedTokenizerBase._set_model_specific_special_tokens = orig_method

    def _load_embed_weight(self):
        embed_cfg = self.cfg.components.get("embed_tokens", {})
        if embed_cfg.get("format") != "safetensors":
            return
        st_path = self.cfg.component_file("embed_tokens")
        try:
            from safetensors.numpy import load_file as _st_load
            weights = _st_load(str(st_path))
            raw = next(iter(weights.values()))
            _dtype_map = {"float16": np.float16, "float32": np.float32,
                          "fp16": np.float16, "fp32": np.float32}
            target = _dtype_map.get(embed_cfg.get("dtype", ""), raw.dtype)
            self._embed_weight = raw.astype(target)
            print(f"[EmbedTokens] loaded {st_path.name}  shape={self._embed_weight.shape}"
                  f"  dtype={self._embed_weight.dtype}")
        except Exception as e:
            print(f"[EmbedTokens] safetensors load failed: {e}")

    # ------------------------------------------------------------------ generate

    def generate(
        self,
        prompt: str,
        image_path: Optional[Any] = None,   # str path, PIL.Image, or None
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
    ) -> str:
        """
        Generate a text response.

        Args:
            prompt:             User text prompt
            image_path:         Optional path to an input image (VLM mode)
            max_new_tokens:     Override config max_new_tokens
            temperature/top_k/top_p/repetition_penalty: Override config sampling params
        """
        if temperature       is not None: self.sampler.temperature        = temperature
        if top_k             is not None: self.sampler.top_k              = top_k
        if top_p             is not None: self.sampler.top_p              = top_p
        if repetition_penalty is not None: self.sampler.repetition_penalty = repetition_penalty
        max_tokens = max_new_tokens or self.cfg.generation.get("max_new_tokens", 512)

        has_image = (
            image_path is not None
            and "vision_encoder" in self.sessions
            and self.cfg.component_run_when("vision_encoder") != "never"
        )

        # ── Step 1: tokenize text + preprocess image (delegates to ImagePreprocessor)
        input_ids, image_features, proc_out = self._preprocess(prompt, image_path, has_image)

        # ── Step 2: embed tokens (if the model has a separate embed_tokens component)
        text_embeds = self._embed(input_ids)

        # ── Step 3: merge image features into text embeddings (VLM) ──────────
        combined = self._merge(input_ids, text_embeds, image_features)

        # ── Step 4: autoregressive generation loop ───────────────────────────
        # proc_out carries image_grid_thw needed for accurate M-RoPE position IDs
        generated = self._generation_loop(input_ids, combined, max_tokens, prompt, image_path,
                                           proc_out=proc_out)

        return self.tokenizer.decode(generated, skip_special_tokens=True)

    # ------------------------------------------------------------------ internals

    def _preprocess(
        self,
        prompt: str,
        image_path: Optional[str],
        has_image: bool,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[Dict]]:
        """
        Tokenize the prompt and, for VLM, run the vision encoder.

        Image preprocessing is fully delegated to self.image_preprocessor
        (ImagePreprocessor in utils.py), which internally selects between
        AutoProcessor and the blocks/preprocess/<name>.py plugin.

        Returns (input_ids, image_features, proc_out).
        proc_out contains image_grid_thw and input_ids (when AutoProcessor is used);
        it is needed for accurate M-RoPE position ID computation.
        """
        image_features: Optional[np.ndarray] = None
        proc_out: Optional[Dict] = None

        if has_image:
            # Accept a PIL.Image directly (lmms_eval passes images as objects)
            # or a file-path string (CLI / demo usage)
            if hasattr(image_path, 'convert'):
                image = image_path.convert("RGB")
            else:
                image = Image.open(image_path).convert("RGB")
            formatted_text = self.formatter.format(prompt, has_image=True)

            # Delegate to ImagePreprocessor — handles AutoProcessor vs plugin choice
            proc_out, ve_feed = self.image_preprocessor.preprocess(
                image, formatted_text, self.cfg.model_dir
            )
            # proc_out contains input_ids when AutoProcessor was used
            if proc_out is not None:
                input_ids = np.asarray(proc_out["input_ids"], dtype=np.int64)
            else:
                input_ids = self.tokenizer(formatted_text, return_tensors="np")["input_ids"].astype(np.int64)

            image_features = self._run_vision_encoder(ve_feed)
        else:
            formatted_text = self.formatter.format(prompt, has_image=False)
            input_ids = self.tokenizer(formatted_text, return_tensors="np")["input_ids"].astype(np.int64)

        if self.verbose:
            print(f"  [Tokenizer] input_ids shape: {input_ids.shape}")
        return input_ids, image_features, proc_out

    def _embed(self, input_ids: np.ndarray) -> Optional[np.ndarray]:
        """Run embed_tokens if available. Returns text_embeds or None."""
        has_embed = "embed_tokens" in self.sessions or self._embed_weight is not None
        if not (self._uses_embeds or has_embed) or not has_embed:
            return None
        return self._run_embed_tokens(input_ids)

    def _merge(
        self,
        input_ids: np.ndarray,
        text_embeds: Optional[np.ndarray],
        image_features: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        """Merge image features into text embeddings (VLM), or return text_embeds as-is."""
        if text_embeds is None:
            return None
        if image_features is not None:
            return self._merge_image_into_text(input_ids, text_embeds, image_features)
        return text_embeds

    def _generation_loop(
        self,
        input_ids: np.ndarray,
        combined: Optional[np.ndarray],
        max_tokens: int,
        prompt: str,
        image_path: Optional[str],
        proc_out: Optional[Dict] = None,
    ) -> List[int]:
        """Autoregressive decode loop. Returns list of generated token IDs.

        proc_out: preprocessor output dict (contains image_grid_thw for M-RoPE).
        When the preprocess plugin exposes compute_position_ids(), it is used for
        the prefill step to produce accurate image-aware M-RoPE position IDs.
        """
        kv_cache = self.kv_manager.empty()
        generated: List[int] = []
        has_embed = "embed_tokens" in self.sessions or self._embed_weight is not None
        use_embeds = self._uses_embeds or has_embed

        if image_path:
            print(f"\nImage:    {image_path}")
        print(f"Prompt:   {prompt}\n\nResponse: ", end="", flush=True)

        t_start = time.time()
        total_embed_time = 0.0

        for step in range(max_tokens):
            if step == 0:
                # Prefill — feed the full context
                curr_input = combined if (use_embeds and combined is not None) else input_ids
                is_embeds  = use_embeds and combined is not None
                seq_len    = curr_input.shape[1]
                attn_mask  = np.ones((1, seq_len), dtype=np.int64) if self._needs_attn_mask else None

                if not self._needs_pos_ids:
                    pos_ids = None
                elif (proc_out is not None
                      and self._preprocess_plugin is not None
                      and hasattr(self._preprocess_plugin, 'compute_position_ids')
                      and self.cfg.image_token_id is not None):
                    # Use accurate M-RoPE position IDs from preprocess plugin.
                    # compute_position_ids(input_ids, proc_out, image_token_id)
                    # encodes image grid (T, H, W) into the 3 rotation sections,
                    # giving each image patch its true spatial position.
                    pos_ids = self._preprocess_plugin.compute_position_ids(
                        input_ids, proc_out, self.cfg.image_token_id
                    )
                else:
                    pos_ids = self.pos_builder.for_prefill(seq_len)
            else:
                # Decode — feed only the latest token
                new_token_id = np.array([[generated[-1]]], dtype=np.int64)
                if use_embeds and has_embed:
                    t0 = time.time()
                    curr_input = self._run_embed_tokens(new_token_id)
                    total_embed_time += time.time() - t0
                    is_embeds = True
                else:
                    curr_input, is_embeds = new_token_id, False
                past_len  = self.kv_manager.past_seq_len
                attn_mask = np.ones((1, past_len + 1), dtype=np.int64) if self._needs_attn_mask else None
                pos_ids   = self.pos_builder.for_decode_step(past_len) if self._needs_pos_ids else None

            dec_inputs = self._build_decoder_inputs(curr_input, is_embeds, attn_mask, pos_ids, kv_cache)
            logits, all_outputs = self._run_decoder(dec_inputs)

            if "action_head" in self.sessions:
                freq = self.cfg.component_run_frequency("action_head")
                every_n = freq.get("every_n_steps", 1) if freq else 1
                if step % every_n == 0:
                    self.sessions["action_head"].run(None, {"hidden_states": logits})

            next_token = self.sampler.sample(logits[0, -1, :], generated)

            if next_token in self.cfg.eos_token_ids:
                break

            generated.append(next_token)
            print(self.tokenizer.decode([next_token]), end="", flush=True)
            kv_cache = self.kv_manager.update_from_outputs(all_outputs, self._decoder_output_names)

        elapsed = time.time() - t_start
        n = len(generated)
        print(f"\n\n{'='*60}")
        if n > 0:
            print(f"Generation : {elapsed:.2f}s | {n} tokens | {n/elapsed:.1f} tok/s")
        print(f"{'='*60}")
        return generated

    # ------------------------------------------------------------------ component runners

    def _run_vision_encoder(self, proc_out: Dict[str, Any]) -> np.ndarray:
        session = self.sessions["vision_encoder"]
        _ort_dtype_map = {
            "tensor(float)":   np.float32,
            "tensor(float16)": np.float16,
            "tensor(int64)":   np.int64,
            "tensor(int32)":   np.int32,
        }
        required_meta = {i.name: i for i in session.get_inputs()}

        if self.verbose:
            print(f"  [VisionEncoder] required: {list(required_meta)}")
            print(f"  [VisionEncoder] provided: {list(proc_out)}")

        vision_inputs: Dict[str, np.ndarray] = {}
        for name, meta in required_meta.items():
            if name in proc_out:
                arr = np.asarray(proc_out[name].numpy() if hasattr(proc_out[name], "numpy") else proc_out[name])
                expected = _ort_dtype_map.get(meta.type)
                if expected is not None and arr.dtype != expected:
                    arr = arr.astype(expected)
                vision_inputs[name] = arr

        # Auto-generate missing attention-mask from pixel_values shape (SmolVLM2)
        pv = vision_inputs.get("pixel_values")
        if pv is not None:
            for name, meta in required_meta.items():
                if name not in vision_inputs and "mask" in name.lower():
                    if   pv.ndim == 5: mask = np.ones((pv.shape[0], pv.shape[1], pv.shape[3], pv.shape[4]), dtype=bool)
                    elif pv.ndim == 4: mask = np.ones((pv.shape[0], pv.shape[2], pv.shape[3]), dtype=bool)
                    else:              mask = np.ones(pv.shape[:2], dtype=bool)
                    expected = _ort_dtype_map.get(meta.type)
                    if expected is not None and expected != bool:
                        mask = mask.astype(expected)
                    vision_inputs[name] = mask
                    if self.verbose:
                        print(f"  [VisionEncoder] Auto-generated '{name}' {mask.shape} (all valid)")
                elif name not in vision_inputs and self.verbose:
                    print(f"  [VisionEncoder] WARNING: required input '{name}' not in processor output")

        t0 = time.time()
        raw_outputs = session.run(None, vision_inputs)
        image_features = raw_outputs[0]
        if self.verbose:
            print(f"  [VisionEncoder] time={time.time()-t0:.3f}s  shape={image_features.shape}")
        if image_features.ndim == 2:
            image_features = image_features[np.newaxis, ...]
        return image_features

    def _run_embed_tokens(self, input_ids: np.ndarray) -> np.ndarray:
        if self._embed_weight is not None:
            return self._embed_weight[input_ids]
        return self.sessions["embed_tokens"].run(None, {"input_ids": input_ids})[0]

    def _merge_image_into_text(
        self,
        input_ids: np.ndarray,
        text_embeds: np.ndarray,
        image_features: np.ndarray,
    ) -> np.ndarray:
        image_token_id = self.cfg.image_token_id
        if image_token_id is None:
            return np.concatenate([image_features, text_embeds], axis=1)

        positions = np.where(input_ids[0] == image_token_id)[0]
        if len(positions) == 0:
            return np.concatenate([image_features, text_embeds], axis=1)

        if len(positions) > 1:
            first, last = int(positions[0]), int(positions[-1])
            before = text_embeds[:, :first, :]
            after  = text_embeds[:, last + 1:, :]
        else:
            pos    = int(positions[0])
            before = text_embeds[:, :pos, :]
            after  = text_embeds[:, pos + 1:, :]

        return np.concatenate([before, image_features, after], axis=1)

    def _build_decoder_inputs(
        self,
        embeds_or_ids: np.ndarray,
        is_embeds: bool,
        attention_mask: Optional[np.ndarray],
        position_ids: Optional[np.ndarray],
        kv_cache: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        inputs: Dict[str, np.ndarray] = {}

        if is_embeds and self._uses_embeds:
            inputs["inputs_embeds"] = embeds_or_ids
        elif not is_embeds and self._uses_input_ids:
            inputs["input_ids"] = embeds_or_ids

        if self._needs_attn_mask and attention_mask is not None:
            inputs["attention_mask"] = attention_mask
        if self._needs_pos_ids and position_ids is not None:
            inputs["position_ids"] = position_ids

        for k, v in kv_cache.items():
            if k in self._decoder_input_names:
                inputs[k] = v

        if self._uses_seqlens_k or self._needs_last_token or self._needs_rope_cache:
            new_seq_len = int(embeds_or_ids.shape[1])
            k0 = self.cfg.kv_input_key_pattern.replace("{i}", "0")
            past_len  = int(kv_cache[k0].shape[2]) if k0 in kv_cache else 0
            total_seq = past_len + new_seq_len

        if self._uses_seqlens_k:
            inputs["seqlens_k"]             = np.array([total_seq - 1], dtype=np.int32)
            inputs["total_sequence_length"] = np.array(total_seq,       dtype=np.int32)
        if self._needs_last_token:
            inputs["last_token_ids"] = np.array([[new_seq_len - 1]], dtype=np.int64)
        if self._needs_rope_cache:
            inputs["rope_cos_cache"] = self._rope_cos
            inputs["rope_sin_cache"] = self._rope_sin

        return inputs

    def _run_decoder(self, inputs: Dict[str, np.ndarray]) -> Tuple[np.ndarray, List[np.ndarray]]:
        outputs = self.sessions["decoder"].run(None, inputs)
        return outputs[0], outputs


# ---------------------------------------------------------------------------
# Inspect helper
# ---------------------------------------------------------------------------

def inspect_model(model_path: str):
    """Print component I/O shapes from ONNX metadata."""
    cfg = ModelZooConfig(model_path)
    sessions = OnnxComponentLoader(cfg, verbose=True).load_all()
    print(f"\n{'='*60}")
    print(f"Model: {cfg.model['name']}  task={cfg.task}")
    print(f"Components: {cfg.component_names}")
    print(f"{'='*60}")
    for name, session in sessions.items():
        print(f"\n[{name}]")
        print("  Inputs:")
        for inp in session.get_inputs():
            print(f"    {inp.name:45s} {inp.type:12s} {inp.shape}")
        print("  Outputs:")
        for out in session.get_outputs():
            print(f"    {out.name:45s} {out.type:12s} {out.shape}")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Unified ONNX Runtime inference for LLM / VLM / VLA models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # VLM inference with image
  python unified_inference.py -m /path/to/vlm_model_dir -i image.jpg -p "Describe this image"

  # Text-only inference
  python unified_inference.py -m /path/to/llm_model_dir -p "What is the capital of France?"

  # Inspect model component I/O
  python unified_inference.py -m /path/to/model_dir --inspect

  # Override generation params
  python unified_inference.py -m /path/to/model_dir -p "Hello" --temperature 0.3 --top-k 10
        """,
    )
    parser.add_argument("-m", "--model",      required=True,        help="Path to model directory (must contain infer_config.json)")
    parser.add_argument("-p", "--prompt",     default="Describe what you see.", help="Text prompt")
    parser.add_argument("-i", "--image",      default=None,         help="Path to input image (VLM mode)")
    parser.add_argument("--max-tokens",       type=int,   default=None, help="Maximum new tokens (overrides config)")
    parser.add_argument("--temperature",      type=float, default=None, help="Sampling temperature (overrides config)")
    parser.add_argument("--top-k",            type=int,   default=None, help="Top-k sampling (overrides config)")
    parser.add_argument("--top-p",            type=float, default=None, help="Top-p nucleus sampling (overrides config)")
    parser.add_argument("--repetition-penalty",type=float,default=None, help="Repetition penalty (overrides config)")
    parser.add_argument("--inspect",          action="store_true",  help="Inspect model component I/O and exit")
    parser.add_argument("-v", "--verbose",    action="store_true",  help="Enable verbose output")

    args = parser.parse_args()

    if args.inspect:
        inspect_model(args.model)
        return

    engine = UnifiedInference(args.model, verbose=args.verbose)
    engine.generate(
        prompt=args.prompt,
        image_path=args.image,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
    )


if __name__ == "__main__":
    main()
