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

Supports:
  • Flat layout  : all ONNX files in one directory (SmolVLM2, Qwen3-VL)
  • Split layout : llm/ + visual/ sub-directories (TensorRT-EdgeLLM)

Usage:
  # Save to central store (default) — resolves automatically for all pipelines:
  python generate_pipeline_config.py -m models/qwen3-1.7B-nvfp4/
  python generate_pipeline_config.py -m models/Qwen3_VL/

  # Save to a custom directory instead:
  python generate_pipeline_config.py -m models/EdgeLLM/qwen3_vl_2b/ -o ./out/
"""

import json
import argparse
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
VISION_CANDIDATES = ["vision_encoder.onnx", "vision_model.onnx", "vision.onnx"]
EMBED_ONNX_CANDIDATES = ["embed_tokens.onnx", "embedding.onnx", "model.onnx"]
EMBED_ST_CANDIDATES   = ["embedding.safetensors"]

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


def _file_field(subdir_var: Optional[str], filename: str) -> str:
    """Return file path string; uses ${var}/ prefix for split layouts."""
    return f"${{{subdir_var}}}/{filename}" if subdir_var else filename


def _find_file(probe: Path, candidates) -> Optional[str]:
    for name in candidates:
        if (probe / name).exists():
            return name
    return None


# ---------------------------------------------------------------------------
# Layout + model-type detection
# ---------------------------------------------------------------------------

def detect_layout(base_dir: Path) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Returns (llm_subdir, visual_subdir, embedding_subdir) relative to base_dir.
    All are None for flat layout.
    """
    if (base_dir / "llm").is_dir():
        llm = "llm"
        visual = "visual" if (base_dir / "visual").is_dir() else None
        embedding = "embedding" if (base_dir / "embedding").is_dir() else None
        print(f"  [Layout] split — llm={llm}  visual={visual}  embedding={embedding}")
        return llm, visual, embedding
    return None, None, None


def detect_model_type(base_dir: Path, llm_probe: Path) -> Tuple[str, bool]:
    """
    Returns (model_type_str, is_edgellm).

    Priority:
      1. EdgeLLM flat config  (llm/config.json with edgellm_version key)
      2. HF config.json       → model_type  (more specific than genai_config)
      3. genai_config.json    → model.type  (may report the text-backbone type)
    """
    is_edgellm = False
    model_type = "unknown"

    # 1. EdgeLLM: llm/config.json has a flat schema with 'edgellm_version'
    edgellm_cfg = _load_json(llm_probe / "config.json")
    if "edgellm_version" in edgellm_cfg or "engine_role" in edgellm_cfg:
        is_edgellm = True
        model_type = edgellm_cfg.get("model", model_type)
        print(f"  [ModelType] EdgeLLM detected — model={model_type}")
        return model_type, is_edgellm

    # 2. Standard HF config.json (checked before genai_config — genai may report
    #    the text-backbone type e.g. "llama" instead of the top-level "smolvlm")
    hf_cfg = _load_json(base_dir / "config.json")
    if hf_cfg and hf_cfg.get("model_type"):
        model_type = hf_cfg["model_type"]
        print(f"  [ModelType] from config.json → {model_type}")
        return model_type, is_edgellm

    # For split layouts (llm/ + visual/), the HF config.json may live in the
    # llm subdirectory rather than at the model root.
    if llm_probe != base_dir:
        hf_cfg = _load_json(llm_probe / "config.json")
        if hf_cfg and hf_cfg.get("model_type"):
            model_type = hf_cfg["model_type"]
            print(f"  [ModelType] from llm/config.json → {model_type}")
            return model_type, is_edgellm

    # 3. genai_config.json fallback
    for search_dir in (base_dir, llm_probe):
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

def build_pipeline_config(
    model_path: Path,
    llm_dir: Optional[str] = None,
    visual_dir: Optional[str] = None,
    embedding_dir: Optional[str] = None,
) -> Dict[str, Any]:
    base_dir     = model_path.resolve()
    llm_probe    = base_dir / llm_dir    if llm_dir    else base_dir
    visual_probe = base_dir / visual_dir if visual_dir else base_dir
    embed_probe  = base_dir / embedding_dir if embedding_dir else base_dir

    model_type, is_edgellm = detect_model_type(base_dir, llm_probe)
    model_type_lower = model_type.lower()

    # ── 1. model section (task only — eos/image token IDs read from files at runtime) ──
    task         = "llm"
    preprocessor = None
    for key, val in PREPROCESSOR_MAP.items():
        if key in model_type_lower:
            preprocessor = val
            break

    # ── 2. Components ────────────────────────────────────────────────────────
    components: Dict[str, Any] = {}

    # Vision encoder
    _visual_var = "visual" if (visual_dir and visual_probe != base_dir) else None
    ve_file = _find_file(visual_probe, VISION_CANDIDATES)
    # For split layout (e.g. EdgeLLM), visual/model.onnx is the vision encoder
    if ve_file is None and _visual_var and (visual_probe / "model.onnx").exists():
        ve_file = "model.onnx"
    if ve_file:
        ve_comp: Dict[str, Any] = {"file": _file_field(_visual_var, ve_file)}
        if _has_external_data(visual_probe, ve_file):
            ve_comp["external_data"] = True
        if preprocessor:
            ve_comp["preprocessor"] = preprocessor
        ve_comp["run_when"] = "has_image"   # component-level run condition
        components["vision_encoder"] = ve_comp
        task = "vlm"

    # embed_tokens — ONNX preferred, safetensors fallback (EdgeLLM)
    # mobius-exported VLMs store the embedding model in a separate `embedding/`
    # directory rather than under llm/.
    _embed_var = "embedding" if embedding_dir else None
    et_file = _find_file(embed_probe, EMBED_ONNX_CANDIDATES)
    if et_file:
        et_comp: Dict[str, Any] = {"file": _file_field(_embed_var, et_file)}
        if _has_external_data(embed_probe, et_file):
            et_comp["external_data"] = True
        components["embed_tokens"] = et_comp
    else:
        st_file = _find_file(embed_probe, EMBED_ST_CANDIDATES)
        if st_file:
            et_comp = {"file": _file_field(_embed_var, st_file), "format": "safetensors"}
            if is_edgellm:
                et_comp["dtype"] = "float16"
            components["embed_tokens"] = et_comp

    # Decoder
    _llm_var = "llm" if llm_dir else None
    dec_file = _find_file(llm_probe, DECODER_CANDIDATES)
    if dec_file is None:
        dec_file = "decoder_model_merged.onnx"  # placeholder
    dec_comp: Dict[str, Any] = {"file": _file_field(_llm_var, dec_file)}
    if _has_external_data(llm_probe, dec_file):
        dec_comp["external_data"] = True

    # Export-specific flags — only write when non-default
    pos_mode = "mrope_sections_first" if model_type_lower in MROPE_MODELS else None
    if pos_mode:
        dec_comp["position_ids"] = {"mode": pos_mode}
    if is_edgellm:
        dec_comp["attention_scheme"]  = "seqlens_k"
        dec_comp["logits_selection"]  = "last_token_gather"

    components["decoder"] = dec_comp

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

    # paths / tokenizer for split layout
    if llm_dir or visual_dir or embedding_dir:
        paths: Dict[str, str] = {}
        if visual_dir:
            paths["visual"] = visual_dir
        if llm_dir:
            paths["llm"] = llm_dir
        if embedding_dir:
            paths["embedding"] = embedding_dir
        cfg["paths"] = paths
        if llm_dir:
            cfg["tokenizer"] = {"dir": "${llm}"}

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
  python generate_pipeline_config.py -m models/qwen3-1.7B-nvfp4/llm/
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

    # Auto-detect layout and build config
    llm_dir, visual_dir, embedding_dir = detect_layout(model_path)
    print(f"\nGenerating pipeline config for: {model_path}")
    cfg = build_pipeline_config(
        model_path, llm_dir=llm_dir, visual_dir=visual_dir, embedding_dir=embedding_dir
    )

    model_type = cfg["model"].get("_detected_type", "")
    if not model_type:
        # Re-detect to get the model_type for the filename
        llm_probe = model_path / llm_dir if llm_dir else model_path
        model_type, _ = detect_model_type(model_path, llm_probe)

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
