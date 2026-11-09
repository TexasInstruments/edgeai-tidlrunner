#!/usr/bin/env python3
"""
Generate and register a pipeline config in the central store.

Reads a model directory, detects its architecture (model_type, layout, ONNX
filenames), and writes a <model_type>.json into the pipeline_configs/ central
store (this directory).  The config is then auto-resolved for all LM pipelines
(lmevaluate, lmdemo, lminfer) without any per-model path configuration.

Contains ONLY what cannot be derived from ONNX introspection or the tokenizer:
  • Component ONNX file names  (+ external_data when .data files are present)
  • Preprocessor name for the vision encoder
  • Pipeline execution order and stage definitions
  • Decoder export-specific flags: position_ids.mode, attention_scheme, logits_selection

Everything else — KV cache structure (num_layers, num_kv_heads, head_dim, dtype,
input/output name patterns) — is read from the ONNX decoder at runtime.

Folder layout: none is assumed.  Each component file is looked up in the folder
given with -m first, then in its subfolders (any name, breadth-first, up to
MAX_SEARCH_DEPTH levels); the shallowest match wins and the config stores its path
relative to -m.  Generic names (model.onnx, model_converted.onnx, ...) are used by
decoders, embedders and vision encoders alike, so their role is read from the ONNX
graph (KV cache / logits → decoder, inputs_embeds output → embed_tokens, float
input without token ids → vision_encoder); a graph that cannot be classified is
only accepted as the decoder.  The embedding may be an ONNX model or an
embedding.safetensors file.

Usage:
  # Save to central store (default) — resolves automatically for all pipelines:
  python generate_pipeline_config.py -m models/qwen3-1.7B-nvfp4/
  python generate_pipeline_config.py -m models/Qwen3_VL/

  # Save to a custom directory instead:
  python generate_pipeline_config.py -m models/EdgeLLM/qwen3_vl_2b/ -o ./out/
"""

import json
import re
import argparse
import functools
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Candidate filename lists
# ---------------------------------------------------------------------------

DECODER_CANDIDATES = [
    "model_converted.onnx",       # EdgeLLM converted (most common for nvfp4/fp16)
    "model_converted_nvfp4.onnx",
    "model_converted_fp16.onnx",
    "model_gqa.onnx",             # GQA-optimised exports
    "decoder_model_merged.onnx",
    "decoder_model.onnx",
    "model.onnx",
    "decoder.onnx",
]
VISION_CANDIDATES = ["vision_encoder.onnx", "vision_model.onnx", "vision.onnx", "model.onnx"]
EMBED_ONNX_CANDIDATES = ["embed_tokens.onnx", "embedding.onnx", "model.onnx"]
EMBED_ST_CANDIDATES   = ["embedding.safetensors"]
EMBED_CANDIDATES      = EMBED_ONNX_CANDIDATES + EMBED_ST_CANDIDATES
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model")

# Subfolder levels searched below the -m folder (0 = the folder itself).
MAX_SEARCH_DEPTH = 3

# model_type → central store filename (must match PipelineConfigResolver._MODEL_TYPE_MAP)
MODEL_TYPE_TO_FILENAME: Dict[str, str] = {
    "qwen3":         "qwen3.json",
    "qwen3_text":    "qwen3.json",
    "qwen3_vl":      "qwen3_vl.json",
    "qwen3_vl_text": "qwen3_vl.json",
    "qwen2_vl":      "qwen2_vl.json",
    "qwen2.5-vl":    "qwen2_vl.json",
    "smolvlm":       "smolvlm.json",
    "smolvlm2":      "smolvlm.json",
}

# model_type → preprocessors/<name>.py
PREPROCESSOR_MAP: Dict[str, str] = {
    "smolvlm":        "smolvlm",
    "qwen2_vl":       "qwen2_vl",
    "qwen3_vl":       "qwen3_vl",
    "qwen3_vl_text":  "qwen2_vl",   # EdgeLLM model name
}

# model_types that use mrope_sections_first position IDs
MROPE_MODELS = {"qwen2_vl", "qwen3_vl", "qwen3_vl_text"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> Dict:
    if path.exists():
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _has_external_data(probe: Path, onnx_file: str) -> bool:
    return (probe / (onnx_file + ".data")).exists() or any(
        f.suffix == ".data" for f in probe.iterdir() if f.is_file()
    )


def _subdirs(path: Path) -> list:
    try:
        return sorted(c for c in path.iterdir() if c.is_dir() and not c.name.startswith("."))
    except OSError:
        return []


def _search_levels(root: Path) -> list:
    """[[root], [its subfolders], [their subfolders], ...] — any folder names, hidden ones skipped."""
    levels = [[root]]
    for _ in range(MAX_SEARCH_DEPTH):
        levels.append([c for d in levels[-1] for c in _subdirs(d)])
    return levels


_LM_INPUTS = ("inputs_embeds", "input_ids")

# Roles a generic-named ONNX may fill.  An unrecognisable graph is only trusted as the
# decoder (the previous name-based behaviour); vision/embedding need a positive match.
_ROLE_ACCEPTS = {
    "decoder":        ("decoder", "unknown"),
    "embed_tokens":   ("embed_tokens",),
    "vision_encoder": ("vision_encoder",),
}


@functools.lru_cache(maxsize=None)
def _onnx_role(path: Path) -> str:
    """
    Role of a generic-named ONNX file, read from its graph (external weights are not loaded):
    'decoder', 'embed_tokens', 'vision_encoder' or 'unknown'.
    """
    try:
        import onnx
    except ImportError as e:
        raise RuntimeError(
            f"the `onnx` package is required to tell apart decoder / embedding / vision files "
            f"that share generic names (found {path}).  Run this script from the tidlrunner "
            f"environment, or `pip install onnx`."
        ) from e
    try:
        graph = onnx.load(str(path), load_external_data=False).graph
    except Exception as e:
        print(f"  [Warning] cannot read {path} ({type(e).__name__}: {e}) — "
              f"accepting it only as the decoder")
        return "unknown"
    ins  = [i.name for i in graph.input]
    outs = [o.name for o in graph.output]
    # Same KV-cache name tests the runtime uses to recognise a decoder.
    if ("logits" in outs
            or any(re.search(r"(present|kv).*key", n, re.IGNORECASE) for n in outs)
            or any(re.search(r"past.*key", n, re.IGNORECASE) for n in ins)):
        return "decoder"
    if "inputs_embeds" in outs:
        return "embed_tokens"
    if any(n in ins for n in _LM_INPUTS):
        return "decoder"      # language-model inputs but unusual output names
    float_types = (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16,
                   onnx.TensorProto.BFLOAT16, onnx.TensorProto.DOUBLE)
    if graph.input and graph.input[0].type.tensor_type.elem_type in float_types:
        return "vision_encoder"   # consumes pixels/features, not token ids
    return "unknown"


def _find_file(levels, candidates, role: str) -> Optional[Path]:
    """
    Best candidate (priority order) of the first folder, shallowest level first, that has one.
    Generic model*.onnx names only match when the graph fits `role`.
    """
    for level in levels:
        hits = []
        for d in level:
            for name in candidates:
                f = d / name
                if not f.is_file():
                    continue
                if (name.startswith("model") and name.endswith(".onnx")
                        and _onnx_role(f) not in _ROLE_ACCEPTS[role]):
                    continue
                hits.append(f)
                break
        if hits:
            if len(hits) > 1:
                print(f"  [Warning] {role}: {len(hits)} folders at the same depth qualify — "
                      f"using {hits[0]}; also found: {', '.join(str(h) for h in hits[1:])}. "
                      f"Point -m at the one model folder you want.")
            return hits[0]
    return None


def _find_tokenizer_dir(levels, preferred: Path) -> Optional[Path]:
    for d in [preferred] + [d for level in levels for d in level]:
        if any((d / name).is_file() for name in TOKENIZER_FILES):
            return d
    return None


# ---------------------------------------------------------------------------
# Model-type detection
# ---------------------------------------------------------------------------

def detect_model_type(base_dir: Path, decoder_dir: Path) -> Tuple[str, bool]:
    """
    Returns (model_type_str, is_edgellm).

    Priority:
      1. EdgeLLM flat config  (decoder folder's config.json with edgellm_version key)
      2. HF config.json       → model_type  (more specific than genai_config)
      3. genai_config.json    → model.type  (may report the text-backbone type)
    """
    is_edgellm = False
    model_type = "unknown"

    # 1. EdgeLLM: the decoder folder's config.json has a flat schema with 'edgellm_version'
    edgellm_cfg = _load_json(decoder_dir / "config.json")
    if "edgellm_version" in edgellm_cfg or "engine_role" in edgellm_cfg:
        is_edgellm = True
        model_type = edgellm_cfg.get("model", model_type)
        print(f"  [ModelType] EdgeLLM detected — model={model_type}")
        return model_type, is_edgellm

    # 2. Standard HF config.json (checked before genai_config — genai may report
    #    the text-backbone type e.g. "llama" instead of the top-level "smolvlm")
    hf_cfg = _load_json(base_dir / "config.json")
    # LeRobot policy checkpoints (SmolVLA, Pi05) use "type" instead of "model_type"
    if hf_cfg and (hf_cfg.get("model_type") or hf_cfg.get("type")):
        model_type = hf_cfg.get("model_type") or hf_cfg["type"]
        print(f"  [ModelType] from config.json → {model_type}")
        return model_type, is_edgellm

    # The HF config.json may live next to the decoder rather than at the model root.
    if decoder_dir != base_dir:
        hf_cfg = _load_json(decoder_dir / "config.json")
        if hf_cfg and hf_cfg.get("model_type"):
            model_type = hf_cfg["model_type"]
            print(f"  [ModelType] from {decoder_dir.relative_to(base_dir).as_posix()}/config.json → {model_type}")
            return model_type, is_edgellm

    # 3. genai_config.json fallback
    for search_dir in (base_dir, decoder_dir):
        genai = _load_json(search_dir / "genai_config.json")
        if genai:
            t = genai.get("model", {}).get("type", "")
            if t:
                model_type = t
                print(f"  [ModelType] from genai_config.json → {model_type}")
                return model_type, is_edgellm

    return model_type, is_edgellm


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------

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


def build_pipeline_config(model_path: Path) -> Dict[str, Any]:
    base_dir = model_path.resolve()
    levels   = _search_levels(base_dir)

    def rel(p: Path) -> str:
        return p.relative_to(base_dir).as_posix()

    # The decoder is located first: its folder also holds the model's config.json.
    dec_file    = _find_file(levels, DECODER_CANDIDATES, "decoder")
    decoder_dir = dec_file.parent if dec_file else base_dir

    model_type, is_edgellm = detect_model_type(base_dir, decoder_dir)
    model_type_lower = model_type.lower()
    if model_type_lower in VLA_MODELS:
        return _build_vla_config(base_dir, model_type_lower)

    # ── 1. model section (task only — eos/image token IDs read from files at runtime) ──
    task         = "llm"
    preprocessor = None
    for key, val in PREPROCESSOR_MAP.items():
        if key in model_type_lower:
            preprocessor = val
            break

    # ── 2. Components ────────────────────────────────────────────────────────
    components: Dict[str, Any] = {}

    def component(f: Path) -> Dict[str, Any]:
        comp: Dict[str, Any] = {"file": rel(f)}
        if f.suffix == ".onnx" and _has_external_data(f.parent, f.name):
            comp["external_data"] = True
        return comp

    # Vision encoder
    ve_file = _find_file(levels, VISION_CANDIDATES, "vision_encoder")
    if ve_file:
        ve_comp = component(ve_file)
        if preprocessor:
            ve_comp["preprocessor"] = preprocessor
        ve_comp["run_when"] = "has_image"   # component-level run condition
        components["vision_encoder"] = ve_comp
        task = "vlm"

    # embed_tokens — an ONNX embedder or an embedding.safetensors weight file
    et_file = _find_file(levels, EMBED_CANDIDATES, "embed_tokens")
    if et_file:
        et_comp = component(et_file)
        if et_file.suffix == ".safetensors":
            et_comp["format"] = "safetensors"
            if is_edgellm:
                et_comp["dtype"] = "float16"
        components["embed_tokens"] = et_comp

    # Decoder
    if dec_file is None:
        print(f"  [WARNING] no decoder ONNX found under {base_dir} "
              f"(tried: {', '.join(DECODER_CANDIDATES)}) — writing a placeholder; "
              f"edit components.decoder.file in the generated config")
        dec_comp: Dict[str, Any] = {"file": "decoder_model_merged.onnx"}
    else:
        dec_comp = component(dec_file)

    # Export-specific flags — only write when non-default
    pos_mode = "mrope_sections_first" if model_type_lower in MROPE_MODELS else None
    if pos_mode:
        dec_comp["position_ids"] = {"mode": pos_mode}
    if is_edgellm:
        dec_comp["attention_scheme"]  = "seqlens_k"
        dec_comp["logits_selection"]  = "last_token_gather"

    components["decoder"] = dec_comp

    for name, comp in components.items():
        print(f"  [Found] {name:<14} → {comp['file']}")

    # ── 3. Pipeline ──────────────────────────────────────────────────────────
    is_vlm   = "vision_encoder" in components
    has_embed = "embed_tokens" in components
    execution_order = []
    if is_vlm:
        execution_order.append("vision_encoder")
    if has_embed:
        execution_order.append("embed_tokens")
    execution_order.append("decoder")

    stages = [{"name": "tokenize", "type": "tokenize", "run_phase": "prefill"}]
    if is_vlm:
        stages.append({"name": "vision_encode", "type": "component",
                        "component": "vision_encoder",
                        "run_when": "has_image", "run_phase": "prefill"})
    if has_embed:
        stages.append({"name": "embed", "type": "component",
                        "component": "embed_tokens", "run_phase": "both"})
    if is_vlm:
        stages.append({"name": "merge", "type": "merge_multimodal",
                        "run_when": "has_image", "run_phase": "prefill"})
    stages += [
        {"name": "decode",     "type": "component", "component": "decoder", "run_phase": "both"},
        {"name": "sample",     "type": "sample",    "run_phase": "both"},
        {"name": "detokenize", "type": "detokenize","run_phase": "both"},
    ]
    pipeline = {"execution_order": execution_order, "stages": stages}

    # ── 4. Assemble ──────────────────────────────────────────────────────────
    cfg: Dict[str, Any] = {"pipeline_version": "1.0"}

    # model section — task only; eos/image token IDs read from model files at runtime
    cfg["model"] = {"task": task}

    # tokenizer folder — only needed when it is not the model folder itself
    tok_dir = _find_tokenizer_dir(levels, decoder_dir)
    if tok_dir and tok_dir != base_dir:
        cfg["tokenizer"] = {"dir": rel(tok_dir)}

    cfg["components"] = components
    cfg["pipeline"]   = pipeline

    return cfg


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    # Central store = the directory that contains this script
    _CENTRAL_STORE = Path(__file__).parent

    parser = argparse.ArgumentParser(
        description="Generate a pipeline config and register it in the central store.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
  # Register in central store (default) — auto-resolved for all LM pipelines:
  python generate_pipeline_config.py -m models/qwen3-1.7B-nvfp4/
  python generate_pipeline_config.py -m models/Qwen3_VL/

  # Save to a custom directory instead of the central store:
  python generate_pipeline_config.py -m models/MyModel/ -o ./out/

Central store: {_CENTRAL_STORE}
        """,
    )
    parser.add_argument("-m", "--model",  required=True,
                        help="Path to model directory")
    parser.add_argument("-o", "--output", default=None,
                        help="Output directory (default: central pipeline_configs/ store)")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: model path does not exist: {model_path}")
        return 1

    model_path = model_path.resolve()

    print(f"\nGenerating pipeline config for: {model_path}")
    try:
        cfg = build_pipeline_config(model_path)
    except RuntimeError as e:
        print(f"Error: {e}")
        return 1

    if args.output:
        # User specified a custom output directory
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "pipeline_config.json"
    else:
        # Default: save to the MODEL DIRECTORY as pipeline_config.json
        # (central store templates are generic fallbacks — do not overwrite them
        # with model-specific filenames that may not apply to other models)
        output_file = model_path / "pipeline_config.json"
        print(f"  → Model directory: {output_file}")

    with open(output_file, "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"\n✅ Saved: {output_file}")
    print(f"   task={cfg['model']['task']}  components={list(cfg['components'].keys())}")
    return 0


if __name__ == "__main__":
    exit(main())
