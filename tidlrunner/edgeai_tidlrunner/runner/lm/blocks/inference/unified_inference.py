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


def _image_component(components: Dict[str, Any]) -> Dict[str, Any]:
    """The component that names the preprocessor plugin: vision_encoder, or vae_encoder for Cosmos3."""
    return components.get("vision_encoder") or components.get("vae_encoder") or {}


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

        # VLA (e.g. SmolVLA): no text decoder, tokenizer is fetched by name, and
        # actions come from generate_actions() instead of generate().
        if self.cfg.task == "vla":
            self._init_vla()
            return

        # 2. Introspect decoder I/O to know which inputs it expects
        self._introspect_decoder()

        # 3. Load per-model preprocessor plugin (NumPy fallback for VLM image prep)
        self._preprocess_plugin = self._load_preprocess_plugin(self.cfg)
        if self._preprocess_plugin:
            _pp_name = _image_component(self.cfg.components).get("preprocessor", "")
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

    def _init_vla(self):
        self._preprocess_plugin = self._load_preprocess_plugin(self.cfg)
        if self._preprocess_plugin is None:
            raise RuntimeError("VLA pipeline needs a vision_encoder preprocessor (e.g. 'smolvla')")
        if not HAS_TRANSFORMERS:
            raise RuntimeError("transformers is required. Install: pip install transformers")
        self.rng = np.random.default_rng(42)
        if self._is_gr00t():
            # GR00T N1.7 tokenizes inside its own preprocessor (chat template + image tokens)
            self._gr00t_pre = self._preprocess_plugin.Gr00tN17Preprocessor(self.cfg.model_dir, self.cfg.vla_config)
            return
        if self._is_cosmos3():
            # Cosmos3 builds its canvas, JSON prompt and tokens in its own preprocessor
            self._cosmos3_pre = self._preprocess_plugin.Cosmos3EdgePreprocessor(self.cfg.model_dir, self.cfg.vla_config)
            return
        # The export directory has no tokenizer files; load by name from vla_config.
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.cfg.vla_config["tokenizer_name"], padding_side="right")

    def _vla_preprocessor(self) -> str:
        return _image_component(self.cfg.components).get("preprocessor", "")

    def _is_smolvla(self) -> bool:
        return self._vla_preprocessor() == "smolvla"

    def _is_pi05(self) -> bool:
        return self._vla_preprocessor() == "pi05"

    def _is_gr00t(self) -> bool:
        return self._vla_preprocessor() == "gr00t_n17"

    def _is_cosmos3(self) -> bool:
        return self._vla_preprocessor() == "cosmos3_edge"

    @staticmethod
    def _load_preprocess_plugin(cfg: ModelZooConfig):
        """
        Load the named preprocessor from the shared models/ directory.

        The name is read from infer_config.json: vision_encoder.preprocessor.
        The module must expose:
            preprocess_image(image: PIL.Image, model_dir: Path) -> dict[str, np.ndarray]

        Returns the loaded module, or None if no preprocessor is configured.
        """
        name = _image_component(cfg.components).get("preprocessor")
        if not name:
            return None
        # unified_inference.py lives in lmdemo_/; models/ is three levels up:
        # lmdemo_/ → pipelines/ → lm/ → models/
        models_dir = Path(__file__).parent.parent.parent / "models"
        plugin_path = models_dir / f"{name}.py"
        if not plugin_path.exists():
            print(f"[Preprocess] WARNING: models/{name}.py not found — "
                  f"image preprocessing will fall back to AutoProcessor only")
            return None
        import importlib.util
        spec = importlib.util.spec_from_file_location(f"models.{name}", plugin_path)
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "preprocess_image"):
            print(f"[Preprocess] WARNING: models/{name}.py has no preprocess_image() — ignoring")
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

        # Sanity check: a decoder should not have only "input_ids" with no KV
        # outputs — if that is the case the embed_tokens file is probably loaded
        # under the "decoder" component name (files swapped in pipeline_config.json).
        outs = set(self._decoder_output_names)
        has_kv_output = any(re.search(r"(present|kv).*key", n, re.IGNORECASE) for n in outs)
        if "input_ids" in ins and not has_kv_output and "inputs_embeds" not in ins:
            print(
                "[WARNING] The 'decoder' component session has only 'input_ids' as input "
                "and no KV-cache outputs — it may be an embedding model loaded under the "
                "wrong component name.  Check that 'decoder.file' in pipeline_config.json "
                "points to the decoder ONNX, not the embedding ONNX (they may be swapped)."
            )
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

    def _run_component(self, name: str, **feeds) -> Dict[str, np.ndarray]:
        sess = self.sessions[name]
        return dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds)))

    def generate_actions(
        self,
        images: Any,                              # {camera_key: image} or list in camera order
        task: str,
        state: Optional[np.ndarray] = None,       # raw proprioceptive state [state_dim]; zeros if None
    ) -> np.ndarray:
        """VLA path: returns the denormalized action chunk [chunk_size, action_dim]."""
        cfg, run = self.cfg, self._run_component

        if self._is_cosmos3():          # video-diffusion policy: own UniPC loop, no state input
            return self._generate_actions_cosmos3(images, task)

        if state is None:
            state = np.zeros(cfg.vla_config["state_dim"], dtype=np.float32)
        state = np.asarray(state, dtype=np.float32).reshape(1, -1)

        # Each prefix function returns the model-specific inputs of action_decoder (everything but the
        # noisy action and the timestep).
        if self._is_smolvla():
            decoder_feeds = self._vla_prefix_smolvla(images, task, state)
        elif self._is_pi05():
            decoder_feeds = self._vla_prefix_pi05(images, task, state)
        elif self._is_gr00t():
            decoder_feeds = self._vla_prefix_gr00t(images, task, state)
        else:
            raise ValueError(f"Unsupported VLA preprocessor '{self._vla_preprocessor()}'")

        n = cfg.num_denoise_steps
        actions = self.rng.standard_normal((1, cfg.chunk_size, cfg.max_action_dim)).astype(np.float32)
        for step in range(n):
            if self._is_gr00t():        # t = 0 -> 1, integer timestep buckets
                t = np.full((1,), int(step / n * cfg.vla_config["num_timestep_buckets"]), dtype=np.int64)
                dt = 1.0 / n
            else:                       # t = 1 -> 0
                dt = -1.0 / n
                t = np.full((1,), 1.0 + step * dt, dtype=np.float32)
            velocity = run("action_decoder", noisy_action=actions, timestep=t, **decoder_feeds)["velocity"]
            actions = actions + dt * velocity

        return run("action_denormalizer", action_padded=actions)["action"][0]

    def _generate_actions_cosmos3(self, images: Any, task: str) -> np.ndarray:
        """
        Cosmos3-Edge-Policy (mirrors LeRobot's OmniMoTModel.generate; cosmos3_edge_policy/onnxrt_inference.py for the
        ONNX I/O). The first latent frame is the (clean) VAE latent of the camera canvas, the other frames and all
        actions are sampled with UniPC. The text K/V cache is computed once; every step runs
        diffusion_preprocessing -> diffusion_transformer -> diffusion_decoder (one conditional branch, no guidance).
        Returns the LIBERO action chunk [chunk_size, 7].
        """
        cfg, run = self.cfg, self._run_component
        vla = cfg.vla_config
        pre = self._cosmos3_pre(images, task)
        lat_h, lat_w = pre["latent_hw"]

        # condition frame: VAE latent of the padded canvas, cropped to the content grid
        cond = run("vae_encoder", pixel_values=pre["pixel_values"])["cond_latent"][..., :lat_h, :lat_w]
        text = run("text_encoder", input_ids=pre["input_ids"])          # und_k_i / und_v_i, the transformer's inputs
        n_text = np.array([pre["input_ids"].shape[1]], dtype=np.int64)

        # x_t = noise everywhere except the condition frame, which keeps its clean latent
        video = self.rng.standard_normal((1, cond.shape[1], pre["latent_frames"], lat_h, lat_w)).astype(np.float32)
        video[:, :, :1] = cond
        orig_dim = vla["original_action_dim"]
        actions = self.rng.standard_normal((vla["chunk_size"], vla["max_action_dim"])).astype(np.float32)
        actions[:, orig_dim:] = 0.0

        make = self._preprocess_plugin.UniPCFlowScheduler
        video_sched = make(cfg.num_denoise_steps, vla["sampling_shift"], vla["num_train_timesteps"])
        action_sched = make(cfg.num_denoise_steps, vla["sampling_shift"], vla["num_train_timesteps"])
        for t in video_sched.timesteps:
            pp = run("diffusion_preprocessing", noisy_vision_latent=video, action_tokens=actions[None],
                     timestep=np.array([t], dtype=np.float32), n_text=n_text)
            gen_out = run("diffusion_transformer", gen=pp["gen"], position_ids_gen=pp["position_ids_gen"],
                          **text)["gen_out"]
            out = run("diffusion_decoder", gen_out=gen_out[0])
            video_vel, action_vel = out["vision_velocity"], out["action_velocity"].copy()
            video_vel[:, :, :1] = 0.0                      # the condition frame is not integrated
            action_vel[:, orig_dim:] = 0.0                 # nor are the padded action channels
            video = video_sched.step(video_vel, video)
            actions = action_sched.step(action_vel, actions)

        return self._cosmos3_pre.postprocess_actions(actions)

    def _tokenize_vla(self, text: str) -> Dict[str, np.ndarray]:
        return self.tokenizer(text, max_length=self.cfg.tokenizer_max_length, truncation=True,
                              padding="max_length", return_tensors="np")

    def _vla_prefix_smolvla(self, images: Any, task: str, state: np.ndarray):
        """SmolVLA: images + task + state -> (prefix_pad_mask, KV cache)."""
        run = self._run_component
        pixel_values = self._preprocess_plugin.preprocess_image(images, self.cfg.model_dir)["pixel_values"]
        tok = self._tokenize_vla(task if task.endswith("\n") else task + "\n")

        image_embeds = run("vision_encoder", pixel_values=pixel_values)["image_embeds"]
        prefix = run("language_preprocessing", state=state, image_embeds=image_embeds,
                     input_ids=tok["input_ids"].astype(np.int64),
                     attention_mask=tok["attention_mask"].astype(np.int64))
        kv = run("language_model", input_embeds=prefix["prefix_embeds"],
                 prefix_position_ids=prefix["prefix_position_ids"],
                 attention_mask=prefix["att_2d_masks"])        # kv_cache_key_i / kv_cache_value_i
        return {"prefix_pad_mask": prefix["prefix_pad_mask"], **kv}

    def _vla_prefix_pi05(self, images: Any, task: str, state: np.ndarray):
        """Pi0.5 (mirrors pi05/onnxrt_inference.py): state_normalizer -> prompt -> prefix -> KV."""
        run = self._run_component
        pp = self._preprocess_plugin

        discretized = run("state_normalizer", state=state)["discretized_state"]
        tok = self._tokenize_vla(pp.format_prompt(task, discretized[0]))

        pixel_values = pp.preprocess_image(images, self.cfg.model_dir)["pixel_values"]   # [1, cameras, 3, H, W]
        image_embeds = run("vision_encoder", pixel_values=pixel_values)["image_embeds"]
        image_embeds = image_embeds.reshape(1, pixel_values.shape[1], *image_embeds.shape[1:])

        prefix = run("language_preprocessing", input_ids=tok["input_ids"].astype(np.int64),
                     masks=tok["attention_mask"].astype(bool), image_embeds=image_embeds)
        kv = run("language_model", prefix_embeds=prefix["prefix_embeds"],
                 prefix_att_2d_masks_4d=prefix["prefix_att_2d_masks_4d"],
                 prefix_position_ids=prefix["prefix_position_ids"])
        kv = {f"past_{k}": v for k, v in kv.items()}                 # key_i / value_i -> past_key_i / past_value_i
        return {"prefix_pad_mask": prefix["prefix_pad_mask"], **kv}

    def _vla_prefix_gr00t(self, images: Any, task: str, state: np.ndarray):
        """GR00T N1.7 (mirrors gr00t_n17/onnxrt_inference.py): no KV cache; the backbone output vl_embs
        conditions every denoising step."""
        run = self._run_component
        inp = self._gr00t_pre(images, task, state)
        embodiment_id = np.full((1,), self.cfg.vla_config["embodiment_id"], dtype=np.int64)

        vision_features = run("vision_encoder", pixel_values=inp["pixel_values"])["vision_features"]
        pre = run("language_preprocessing", input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
                  vision_features=vision_features, state=inp["state"], embodiment_id=embodiment_id)
        vl_embs = run("language_model", inputs_embeds=pre["inputs_embeds"], position_ids=inp["position_ids"],
                      deepstack_features=pre["deepstack_features_out"])["vl_embs"]
        return {"state_features": pre["state_features"], "embodiment_id": embodiment_id, "vl_embs": vl_embs,
                "image_mask": pre["image_mask"], "backbone_attention_mask": pre["backbone_attention_mask"]}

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
        # Returns (inputs_embeds, per_layer_inputs) for mobius models, or
        # (text_embeds, None) for standard models.
        text_embeds, per_layer_inputs = self._embed(input_ids, image_features)

        # ── Step 3: merge image features into text embeddings (VLM) ──────────
        combined = self._merge(input_ids, text_embeds, image_features)

        # ── Step 4: autoregressive generation loop ───────────────────────────
        # proc_out carries image_grid_thw needed for accurate M-RoPE position IDs
        generated = self._generation_loop(
            input_ids, combined, max_tokens, prompt, image_path,
            proc_out=proc_out, per_layer_inputs=per_layer_inputs,
        )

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

            image_features = self._run_vision_encoder(ve_feed, image)
        else:
            formatted_text = self.formatter.format(prompt, has_image=False)
            input_ids = self.tokenizer(formatted_text, return_tensors="np")["input_ids"].astype(np.int64)

        if self.verbose:
            print(f"  [Tokenizer] input_ids shape: {input_ids.shape}")
        return input_ids, image_features, proc_out

    def _embed(
        self,
        input_ids: np.ndarray,
        image_features: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Run embed_tokens if available.

        Returns (embeds, per_layer_inputs).

        Delegates to the generic _run_embed which handles mobius, standard,
        safetensors weights, and the no-embed case uniformly.
        """
        return self._run_embed(input_ids, image_features)

    def _run_embed(
        self,
        input_ids: np.ndarray,
        image_features: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Run the embed_tokens component generically for any model type.

        Handles mobius (prefix_ids/image_features/suffix_ids), standard (input_ids),
        safetensors weights, and the no-embed case.

        Returns (embeds, per_layer_inputs).
        """
        has_embed = "embed_tokens" in self.sessions or self._embed_weight is not None
        if not has_embed:
            return None, None

        embed_session = self.sessions.get("embed_tokens")
        if embed_session is None:
            # Safetensors-only embedding weight
            if self._embed_weight is not None:
                return self._embed_weight[input_ids], None
            return None, None

        input_names = {i.name for i in embed_session.get_inputs()}

        if "prefix_ids" in input_names:
            # Mobius-style session: (prefix_ids, image_features, suffix_ids)
            if image_features is not None:
                # Prefill: split input_ids around image_token_id
                image_token_id = self.cfg.image_token_id
                positions = np.where(input_ids[0] == image_token_id)[0]
                if len(positions) == 0:
                    # No image token — treat entire sequence as prefix
                    prefix_ids = input_ids
                    suffix_ids = np.empty((1, 0), dtype=np.int64)
                else:
                    first, last = int(positions[0]), int(positions[-1])
                    prefix_ids = input_ids[:, :first]
                    suffix_ids = input_ids[:, last + 1:]
            else:
                # Decode or text-only: input_ids as prefix, empty features/suffix
                prefix_ids = input_ids
                suffix_ids = np.empty((1, 0), dtype=np.int64)
                empty_features = np.empty(
                    (0, embed_session.get_inputs()[1].shape[1]), dtype=np.float32
                )
                image_features = empty_features

            feeds = {
                "prefix_ids": prefix_ids,
                "image_features": image_features,
                "suffix_ids": suffix_ids,
            }
            outputs = embed_session.run(None, feeds)
            return outputs[0], outputs[1] if len(outputs) > 1 else None

        # Standard session: (input_ids)
        if self._embed_weight is not None:
            return self._embed_weight[input_ids], None

        # Sanity check: if the embed_tokens session expects inputs_embeds it is
        # probably the decoder ONNX loaded under the wrong component name.
        if "inputs_embeds" in input_names:
            raise RuntimeError(
                "The 'embed_tokens' component session expects 'inputs_embeds' as an "
                "input — this looks like the decoder ONNX file, not an embedding model.  "
                "Check that 'embed_tokens.file' and 'decoder.file' in pipeline_config.json "
                "point to the correct ONNX files (they may be swapped)."
            )

        return self.sessions["embed_tokens"].run(None, {"input_ids": input_ids})[0], None

    def _merge(
        self,
        input_ids: np.ndarray,
        text_embeds: Optional[np.ndarray],
        image_features: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        """Merge image features into text embeddings (VLM), or return text_embeds as-is.

        If the embed_tokens component already merged image features internally
        (mobius embedding model), text_embeds already contains the merged result
        and we return it as-is.
        """
        if text_embeds is None:
            return None
        if image_features is not None:
            # Check if embed_tokens already did the merge (mobius model)
            embed_session = self.sessions.get("embed_tokens")
            if embed_session is not None:
                input_names = {i.name for i in embed_session.get_inputs()}
                if "prefix_ids" in input_names:
                    # mobius: merge already done inside embed_tokens
                    return text_embeds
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
        per_layer_inputs: Optional[np.ndarray] = None,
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
                curr_per_layer = per_layer_inputs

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
                    curr_input, curr_per_layer = self._run_embed(new_token_id)
                    total_embed_time += time.time() - t0
                    is_embeds = True
                elif self._uses_embeds and not self._uses_input_ids:
                    # Decoder requires inputs_embeds but no embed component is configured.
                    raise RuntimeError(
                        "Decoder requires 'inputs_embeds' but no embed_tokens component "
                        "or embed weight is available.  Add an 'embed_tokens' entry to "
                        "the pipeline_config.json or load an embedding safetensors file."
                    )
                else:
                    curr_input, is_embeds = new_token_id, False
                    curr_per_layer = None
                past_len  = self.kv_manager.past_seq_len
                attn_mask = np.ones((1, past_len + 1), dtype=np.int64) if self._needs_attn_mask else None
                pos_ids   = self.pos_builder.for_decode_step(past_len) if self._needs_pos_ids else None

            dec_inputs = self._build_decoder_inputs(
                curr_input, is_embeds, attn_mask, pos_ids, kv_cache,
                per_layer_inputs=curr_per_layer,
            )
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

    ORT_DTYPE_MAP = {
        "tensor(float)":   np.float32,
        "tensor(float16)": np.float16,
        "tensor(int64)":   np.int64,
        "tensor(int32)":   np.int32,
    }

    def _run_vision_encoder(
        self, proc_out: Dict[str, Any], pil_image: Optional["Image.Image"] = None
    ) -> np.ndarray:
        """Run the vision encoder ONNX session and return image features."""
        session = self.sessions["vision_encoder"]
        required_meta = {i.name: i for i in session.get_inputs()}

        if self.verbose:
            print(f"  [VisionEncoder] required: {list(required_meta)}")
            print(f"  [VisionEncoder] provided: {list(proc_out)}")

        vision_inputs: Dict[str, np.ndarray] = {}

        # Build 'input_image' from a PIL image when the ONNX model expects it
        # (mobius-exported models use 'input_image' [1, 3, H, W], not
        # patch-based 'pixel_values').
        self._build_input_image_from_pil(required_meta, pil_image, vision_inputs)

        # Map preprocessor output keys to ONNX input names.
        self._map_processor_outputs(required_meta, proc_out, vision_inputs)

        # Auto-generate missing attention-mask from pixel_values shape (SmolVLM2)
        self._auto_generate_attention_mask(required_meta, vision_inputs)

        t0 = time.time()
        raw_outputs = session.run(None, vision_inputs)
        image_features = raw_outputs[0]
        if self.verbose:
            print(f"  [VisionEncoder] time={time.time()-t0:.3f}s  shape={image_features.shape}")
        return image_features

    def _build_input_image_from_pil(
        self,
        required_meta: Dict[str, Any],
        pil_image: Optional["Image.Image"],
        vision_inputs: Dict[str, np.ndarray],
    ) -> None:
        """Build a full-resized 'input_image' tensor from a PIL image."""
        if "input_image" not in required_meta or pil_image is None:
            return
        input_meta = required_meta["input_image"]
        shape = [d if isinstance(d, int) else 640 for d in input_meta.shape]
        if len(shape) == 4:
            _, _, h, w = shape
        elif len(shape) == 3:
            _, h, w = shape
        else:
            h, w = 640, 640
        img = pil_image.convert("RGB").resize((w, h), Image.BICUBIC)
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) / 0.5
        arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
        arr = np.expand_dims(arr, axis=0)  # -> [1, 3, H, W]
        expected = self.ORT_DTYPE_MAP.get(input_meta.type)
        if expected is not None and arr.dtype != expected:
            arr = arr.astype(expected)
        vision_inputs["input_image"] = arr
        if self.verbose:
            print(f"  [VisionEncoder] built 'input_image' from PIL image {arr.shape}")

    def _map_processor_outputs(
        self,
        required_meta: Dict[str, Any],
        proc_out: Dict[str, Any],
        vision_inputs: Dict[str, np.ndarray],
    ) -> None:
        """Map preprocessor output keys to ONNX input names and dtypes."""
        pv_key = "pixel_values" if "pixel_values" in proc_out else None
        for name, meta in required_meta.items():
            if name in vision_inputs:
                continue  # already filled (e.g. input_image from PIL)
            if name in proc_out:
                source = proc_out[name]
            elif pv_key is not None and name != pv_key:
                # Map pixel_values -> the ONNX input's expected name (e.g. 'input_image')
                source = proc_out[pv_key]
            else:
                continue
            arr = np.asarray(source.numpy() if hasattr(source, "numpy") else source)
            expected = self.ORT_DTYPE_MAP.get(meta.type)
            if expected is not None and arr.dtype != expected:
                arr = arr.astype(expected)
            vision_inputs[name] = arr

    def _auto_generate_attention_mask(
        self,
        required_meta: Dict[str, Any],
        vision_inputs: Dict[str, np.ndarray],
    ) -> None:
        """Auto-generate a missing attention-mask from pixel_values shape (SmolVLM2)."""
        pv = vision_inputs.get("pixel_values")
        if pv is None:
            return
        for name, meta in required_meta.items():
            if name in vision_inputs or "mask" not in name.lower():
                continue
            if pv.ndim == 5:
                mask = np.ones((pv.shape[0], pv.shape[1], pv.shape[3], pv.shape[4]), dtype=bool)
            elif pv.ndim == 4:
                mask = np.ones((pv.shape[0], pv.shape[2], pv.shape[3]), dtype=bool)
            else:
                mask = np.ones(pv.shape[:2], dtype=bool)
            expected = self.ORT_DTYPE_MAP.get(meta.type)
            if expected is not None and expected != bool:
                mask = mask.astype(expected)
            vision_inputs[name] = mask
            if self.verbose:
                print(f"  [VisionEncoder] Auto-generated '{name}' {mask.shape} (all valid)")
        # Warn about any remaining required inputs that weren't filled.
        if self.verbose:
            for name in required_meta:
                if name not in vision_inputs:
                    print(f"  [VisionEncoder] WARNING: required input '{name}' not in processor output")

    def _run_embed_tokens(self, input_ids: np.ndarray) -> np.ndarray:
        """Run embed_tokens on a batch of token IDs and return embeddings only.

        Routes through _run_embed() so mobius-style models (prefix_ids /
        image_features / suffix_ids signature) are handled correctly.  The
        standard case (embed session takes input_ids directly) is also covered.
        """
        if self._embed_weight is not None:
            return self._embed_weight[input_ids]
        # _run_embed handles both standard (input_ids) and mobius (prefix/suffix) models.
        embeds, _ = self._run_embed(input_ids, image_features=None)
        if embeds is not None:
            return embeds
        # Fallback: direct call for any embed model that _run_embed didn't handle.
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
        per_layer_inputs: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        inputs: Dict[str, np.ndarray] = {}

        if is_embeds and self._uses_embeds:
            inputs["inputs_embeds"] = embeds_or_ids
        elif not is_embeds and self._uses_input_ids:
            if self._uses_embeds:
                # Decoder declares both input_ids and inputs_embeds; passing raw
                # token IDs when the decoder also requires inputs_embeds will fail.
                # This means embed_tokens is not configured or failed to produce
                # embeddings.  Raise early with a clear message.
                raise RuntimeError(
                    "Decoder requires 'inputs_embeds' but only raw input_ids are "
                    "available (embed_tokens did not run or returned None).  Ensure "
                    "the 'embed_tokens' component is correctly configured in "
                    "pipeline_config.json."
                )
            inputs["input_ids"] = embeds_or_ids
        elif not is_embeds and self._uses_embeds:
            # Decoder requires inputs_embeds but no embeddings were produced.
            raise RuntimeError(
                "Decoder requires 'inputs_embeds' but is_embeds=False — no "
                "embeddings were computed.  Check that the embed_tokens component "
                "is configured in pipeline_config.json and that the embed model "
                "file exists."
            )

        if per_layer_inputs is not None and "per_layer_inputs" in self._decoder_input_names:
            inputs["per_layer_inputs"] = per_layer_inputs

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
