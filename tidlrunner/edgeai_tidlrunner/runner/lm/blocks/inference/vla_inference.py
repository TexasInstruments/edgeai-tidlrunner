#!/usr/bin/env python3
"""
VLA inference: action-chunk generation for the VLA models (SmolVLA, Pi0.5, GR00T N1.7, Cosmos3-Edge-Policy).

VLAInference is the VLA specialization of UnifiedInference (the LLM / VLM engine). Per model it holds the observation -> ONNX-input step
(_vla_prefix_*, or the preprocessor class in models/<name>.py) and the sampling loop; the shared Euler denoise loop
(SmolVLA, Pi0.5, GR00T) is in generate_actions, Cosmos3's UniPC loop in _generate_actions_cosmos3.
It reuses UnifiedInference for config / session loading and the preprocessor plugin lookup.
"""

from typing import Any, Dict, Optional

import numpy as np

from .config import ModelZooConfig
from .loader import OnnxComponentLoader
from .unified_inference import UnifiedInference, _image_component

try:
    from transformers import AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


class VLAInference(UnifiedInference):
    """VLA models: no text decoder, actions from generate_actions() instead of generate()."""

    def __init__(self, config_path: str, verbose: bool = False):
        # Not super().__init__(): that sets up the text decoder, tokenizer and KV cache, which a VLA does not have.
        self.verbose = verbose
        self.cfg = ModelZooConfig(config_path)
        if self.cfg.task != "vla":
            raise ValueError(f"VLAInference needs a task=vla pipeline config, got '{self.cfg.task}'")
        self.sessions = OnnxComponentLoader(self.cfg, verbose).load_all()
        self._init_vla()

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
