#!/usr/bin/env python3
"""
VLA model table for generate_pipeline_config.py.

Per model type: the ONNX component names, the preprocessor plugin (models/<name>.py) and a builder for
model.vla_config. Sizes and limits are read from the checkpoint's own files (config.json, policy_preprocessor.json,
...), not from defaults. Adding a VLA means adding its constants, its builder, and one VLA_MODELS entry.

Kept free of heavy imports: generate_pipeline_config.py is also run as a plain script.
"""

import json
from pathlib import Path
from typing import Any, Dict


def _load_json(path: Path) -> Dict:
    if path.exists():
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


# SmolVLA: five ONNX modules in one flat directory. There is no decoder or embed_tokens
# component: token embedding is inside language_preprocessing.onnx.
VLA_BASE_COMPONENTS = [
    "vision_encoder", "language_preprocessing", "language_model",
    "action_decoder", "action_denormalizer",
]

# Pi0.5: SmolVLA's five modules plus state_normalizer (state discretization, run first).
# The tokenizer is described in policy_preprocessor.json rather than config.json.
PI05_COMPONENTS = ["state_normalizer"] + VLA_BASE_COMPONENTS

def _build_vla_components(base_dir: Path, names, preprocessor: str) -> Dict[str, Any]:
    components: Dict[str, Any] = {}
    for name in names:
        onnx_file = f"{name}.onnx"
        if not (base_dir / onnx_file).exists():
            raise FileNotFoundError(f"VLA component not found: {base_dir / onnx_file}")
        comp: Dict[str, Any] = {"file": onnx_file}
        if (base_dir / (onnx_file + ".data")).exists():
            comp["external_data"] = True
        components[name] = comp
    # The preprocessor plugin is named on the image-side component: vision_encoder, or vae_encoder (Cosmos3)
    components["vision_encoder" if "vision_encoder" in components else "vae_encoder"]["preprocessor"] = preprocessor
    return components

def _smolvla_vla_config(base_dir: Path, hf_cfg: Dict, stats: Dict) -> Dict[str, Any]:
    """Sizes and limits come from the checkpoint's LeRobot config.json, not from defaults."""
    width, height = hf_cfg["resize_imgs_with_padding"]      # stored as (width, height)
    inputs = hf_cfg["input_features"]
    return {
        "chunk_size":           hf_cfg["chunk_size"],
        "max_action_dim":       hf_cfg["max_action_dim"],
        "action_dim":           stats["action"]["dim"],
        "num_denoise_steps":    hf_cfg["num_steps"],
        "tokenizer_max_length": hf_cfg["tokenizer_max_length"],
        "tokenizer_name":       hf_cfg["vlm_model_name"],
        "image_width":          width,
        "image_height":         height,
        "image_keys":           [k for k, v in inputs.items() if v["type"] == "VISUAL"],
        "state_dim":            next(v["shape"][0] for v in inputs.values() if v["type"] == "STATE"),
    }

def _pi05_vla_config(base_dir: Path, hf_cfg: Dict, stats: Dict) -> Dict[str, Any]:
    """Sizes and limits come from config.json; the tokenizer from policy_preprocessor.json."""
    tok = next((st["config"] for st in _load_json(base_dir / "policy_preprocessor.json").get("steps", [])
                if st.get("registry_name") == "tokenizer_processor"), None)
    if tok is None:
        raise ValueError(f"No tokenizer_processor step in {base_dir / 'policy_preprocessor.json'}")

    height, width = hf_cfg["image_resolution"]               # square (224, 224) for this checkpoint
    inputs = hf_cfg["input_features"]
    # Padding cameras ("empty_camera_*") are fed as blank images by the pipeline, not supplied by the caller.
    image_keys = [k for k, v in inputs.items() if v["type"] == "VISUAL" and "empty_camera" not in k]
    return {
        "chunk_size":           hf_cfg["chunk_size"],
        "max_action_dim":       hf_cfg["max_action_dim"],
        "action_dim":           stats["action"]["dim"],
        "num_denoise_steps":    hf_cfg["num_inference_steps"],
        "tokenizer_max_length": tok["max_length"],
        "tokenizer_name":       tok["tokenizer_name"],
        "image_width":          width,
        "image_height":         height,
        "image_keys":           image_keys,
        "empty_cameras":        hf_cfg["empty_cameras"],
        "state_dim":            next(v["shape"][0] for v in inputs.values() if v["type"] == "STATE"),
        "max_state_dim":        hf_cfg["max_state_dim"],
    }

# embodiment tag -> projector index. From embodiment_id.json in the GR00T-N1.7 HF checkpoint (not part of the ONNX export).
GR00T_EMBODIMENT_IDS: Dict[str, int] = {"libero_sim": 2}

def _gr00t_vla_config(base_dir: Path, hf_cfg: Dict, stats: Dict) -> Dict[str, Any]:
    """Sizes and limits come from config.json / processor_config.json; the embodiment id from GR00T_EMBODIMENT_IDS.

    The tokenizer is loaded by name (config.json "model_name"). Stats are for one embodiment (stats["embodiment_tag"]).
    """
    tag = stats["embodiment_tag"]
    proc = _load_json(base_dir / "processor_config.json")["processor_kwargs"]
    modality = proc["modality_configs"][tag]
    if tag not in GR00T_EMBODIMENT_IDS:
        raise ValueError(f"Unknown GR00T embodiment '{tag}'; add it to GR00T_EMBODIMENT_IDS")

    height, width = proc["image_target_size"]
    state_keys = modality["state"]["modality_keys"]
    state_stats = _load_json(base_dir / "statistics.json")[tag]["state"]
    return {
        "chunk_size":           hf_cfg["action_horizon"],
        "num_action_steps":     len(modality["action"]["delta_indices"]),   # steps of each chunk that are executed
        "max_action_dim":       hf_cfg["max_action_dim"],
        "action_dim":           stats["action"]["dim"],
        "num_denoise_steps":    hf_cfg["num_inference_timesteps"],
        "num_timestep_buckets": hf_cfg["num_timestep_buckets"],
        "tokenizer_name":       hf_cfg["model_name"],
        "image_width":          width,
        "image_height":         height,
        "crop_fraction":        hf_cfg["crop_fraction"],
        "image_keys":           modality["video"]["modality_keys"],
        "state_keys":           state_keys,
        "state_dim":            sum(len(state_stats[k]["min"]) for k in state_keys),   # a key may span several dims
        "max_state_dim":        hf_cfg["max_state_dim"],
        "embodiment_tag":       tag,
        "embodiment_id":        GR00T_EMBODIMENT_IDS[tag],
    }

# Cosmos3-Edge-Policy: video-diffusion policy. The text encoder (K/V cache), VAE and three diffusion
# modules replace the SmolVLA components; there is no action_denormalizer.onnx.
COSMOS3_COMPONENTS = ["vae_encoder", "text_encoder", "diffusion_preprocessing",
                      "diffusion_transformer", "diffusion_decoder"]

# The LIBERO action processor (not stored in policy_postprocessor.json) turns the model's 10-D action
# [dpos(3), rot6d(6), gripper] into the environment command [dpos(3), axis-angle(3), gripper].
COSMOS3_LIBERO_ACTION_DIM = 7

# UniPC steps per action chunk. Fixed here instead of config.json's num_inference_steps (30): 4 is the
# reference script's default and keeps a chunk fast enough for the benchmark.
COSMOS3_NUM_DENOISE_STEPS = 4

def _cosmos3_vla_config(base_dir: Path, hf_cfg: Dict, stats: Dict) -> Dict[str, Any]:
    """Sizes and sampling settings come from config.json; canvas / prompt / tokenizer from policy_preprocessor.json.

    Action un-normalization is QUANTILES (q01/q99 in the postprocessor .safetensors); the file name is stored,
    the numbers are read at runtime.
    """
    steps = {st["registry_name"]: st for st in _load_json(base_dir / "policy_preprocessor.json").get("steps", [])}
    canvas, prompt, tok = (steps[n]["config"] for n in
                           ("cosmos3_video_canvas_processor", "cosmos3_prompt_processor", "cosmos3_tokenizer_processor"))
    if prompt["use_state"] or hf_cfg.get("use_state"):
        raise ValueError("Cosmos3 with use_state=True is not supported (the state action token changes the ONNX I/O)")
    stats_file = next((st["state_file"] for st in _load_json(base_dir / "policy_postprocessor.json").get("steps", [])
                       if st.get("registry_name") == "unnormalizer_processor"), None)
    if stats_file is None or not (base_dir / stats_file).exists():
        raise FileNotFoundError(f"unnormalizer_processor state file not found in {base_dir} ({stats_file})")

    height, width = canvas["view_size"]
    return {
        "chunk_size":             hf_cfg["chunk_size"],
        "num_action_steps":       hf_cfg["n_action_steps"],
        "max_action_dim":         hf_cfg["max_action_dim"],
        "original_action_dim":    hf_cfg["output_features"]["action"]["shape"][0],
        "action_dim":             COSMOS3_LIBERO_ACTION_DIM,
        "num_denoise_steps":      COSMOS3_NUM_DENOISE_STEPS,
        "guidance_scale":         hf_cfg["guidance_scale"],
        "sampling_shift":         hf_cfg["sampling_shift"],
        "num_train_timesteps":    hf_cfg["num_train_timesteps"],
        "fps":                    prompt["fps"],
        "view_description":       prompt["view_description"],
        "temporal_compression":   canvas["temporal_compression"],
        "spatial_compression":    canvas["spatial_compression"],
        "tokenizer_name":         tok["tokenizer_name"],      # local folder next to config.json
        "image_width":            width,
        "image_height":           height,
        "image_keys":             canvas["camera_keys"],
        "action_stats_file":      stats_file,
    }

# model_type -> (components, preprocessor, vla_config builder)
VLA_MODELS = {
    "smolvla":   (VLA_BASE_COMPONENTS, "smolvla",   _smolvla_vla_config),
    "pi05":      (PI05_COMPONENTS,     "pi05",      _pi05_vla_config),
    "gr00tn1d7": (VLA_BASE_COMPONENTS, "gr00t_n17", _gr00t_vla_config),
    "cosmos3_edge": (COSMOS3_COMPONENTS, "cosmos3_edge", _cosmos3_vla_config),
}

def _build_vla_config(base_dir: Path, model_type: str) -> Dict[str, Any]:
    names, preprocessor, build_vla_config = VLA_MODELS[model_type]
    components = _build_vla_components(base_dir, names, preprocessor)
    hf_cfg = _load_json(base_dir / "config.json")
    stats = _load_json(base_dir / "action_denormalizer_stats.json")
    stages = [{"name": "tokenize", "type": "tokenize"}] + [
        {"name": n, "type": "component", "component": n} for n in names
    ]
    return {
        "pipeline_version": "1.0",
        "model": {"task": "vla", "vla_config": build_vla_config(base_dir, hf_cfg, stats)},
        "components": components,
        "pipeline": {"execution_order": list(names), "stages": stages},
    }
