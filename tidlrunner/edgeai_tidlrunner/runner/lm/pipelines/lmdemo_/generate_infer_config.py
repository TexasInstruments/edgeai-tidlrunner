#!/usr/bin/env python3
"""
Generate infer_config.json from HuggingFace model repository.
"""

import json
import re
import argparse
import os
from pathlib import Path
from typing import Dict, Any, Optional, List


def load_json_file(filepath: Path) -> Dict[str, Any]:
    """Load a JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def _is_quant_dir(name: str) -> bool:
    """Return True if the dir name looks like a quantization label (int4, fp16, awq …)."""
    return bool(re.match(r'^(int|uint|fp|bf|q)\d+$|^(awq|gptq)$', name.lower()))


def get_model_name(model_path: Path) -> str:
    """
    Get model name from config files, falling back to the directory name.
    Skips quantization sub-dir names (int4, fp16, …) and uses the parent instead.
    """
    base = model_path if model_path.is_dir() else model_path.parent

    # 1. Try HF config.json → _name_or_path field (e.g. "Qwen/Qwen3-0.6B")
    cfg_path = base / "config.json"
    if cfg_path.exists():
        try:
            cfg = load_json_file(cfg_path)
            name = cfg.get("_name_or_path", "")
            if name:
                return Path(name).name  # strip org prefix (Qwen/Qwen3-0.6B → Qwen3-0.6B)
        except Exception:
            pass

    # 2. Try genai_config.json → model._name_or_path
    genai_path = base / "genai_config.json"
    if genai_path.exists():
        try:
            g = load_json_file(genai_path)
            name = g.get("model", {}).get("_name_or_path", "")
            if name:
                return Path(name).name
        except Exception:
            pass

    # 3. Use directory name, skipping quant sub-dirs
    dir_name = base.name
    if _is_quant_dir(dir_name):
        dir_name = base.parent.name
    return dir_name


def _fallback_template(tokenizer_config: Dict, model_type: str, is_vlm: bool) -> str:
    """Return a model-appropriate fallback_template string."""
    added = tokenizer_config.get("added_tokens_decoder", {})
    token_strs = {v.get("content", "") for v in added.values() if isinstance(v, dict)}

    img = "{image_placeholder}" if is_vlm else ""
    img_nl = (img + "\n") if is_vlm else ""

    # ChatML  (<|im_start|> / <|im_end|>)
    if "<|im_start|>" in token_strs:
        return (
            f"<|im_start|>user\n{img_nl}{{prompt}}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    # Llama-3 style
    if "<|start_header_id|>" in token_strs:
        return (
            f"<|start_header_id|>user<|end_header_id|>\n\n{img_nl}{{prompt}}"
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    # Llama-2 / Mistral [INST]
    if "[INST]" in token_strs or model_type in ("llama", "mistral"):
        return f"[INST] {img_nl}{{prompt}} [/INST]"
    # Phi-3 / <|user|>
    if "<|user|>" in token_strs:
        return f"<|user|>\n{img_nl}{{prompt}}<|end|>\n<|assistant|>\n"
    # Generic
    return f"user\n{img_nl}{{prompt}}\nassistant\n"


def infer_task(config: Dict[str, Any]) -> str:
    """Infer task (llm, vlm, vla) from config."""
    # Check for vision-related keys
    if "vision_config" in config or "image_token_id" in config:
        return "vlm"
    # Check for audio or other modalities if needed
    # For now, default to llm
    return "llm"


def get_token_id(config: Dict[str, Any], key: str, generation_config: Optional[Dict[str, Any]] = None) -> Any:
    """Get token ID from config or generation_config."""
    # Check generation_config first for certain keys
    if generation_config and key in generation_config:
        val = generation_config[key]
        if val is not None:
            return val
    # Then check main config
    if key in config:
        val = config[key]
        if val is not None:
            return val
    # Defaults
    if key == "bos_token_id":
        return 1
    elif key == "eos_token_id":
        return [2]  # common default
    elif key == "pad_token_id":
        return 0  # common default
    return None


def build_model_zoo_config(
    model_path: Path,
    visual_dir: Optional[str] = None,
    llm_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Build model_zoo_config dictionary from HF model files.

    Args:
        model_path:  HF model directory or config.json path.
        visual_dir:  Subdirectory (relative to model_path) for vision components.
                     When set, enables split-layout with a ``paths`` section and
                     ``${visual}/…`` interpolation in component file paths.
        llm_dir:     Subdirectory for LLM/decoder components (embed_tokens, decoder).
                     When set, tokenizer is also expected here.
    """
    # ── 1. Layout detection ──────────────────────────────────────────────────
    base_dir = model_path if model_path.is_dir() else model_path.parent

    # Auto-detect EdgeLLM split layout before loading any config files,
    # so configs are read from the right directory (llm/ subdir).
    if not visual_dir and not llm_dir:
        if base_dir.name == "llm":
            base_dir  = base_dir.parent
            llm_dir   = "llm"
            if (base_dir / "visual").is_dir():
                visual_dir = "visual"
        elif (base_dir / "llm").is_dir():
            llm_dir = "llm"
            if (base_dir / "visual").is_dir():
                visual_dir = "visual"
        if llm_dir:
            print(f"  [AutoDetect] base={base_dir}  llm={llm_dir}"
                  + (f"  visual={visual_dir}" if visual_dir else ""))

    llm_probe    = base_dir / llm_dir    if llm_dir    else base_dir
    visual_probe = base_dir / visual_dir if visual_dir else base_dir

    # ── 2. Config file loading ───────────────────────────────────────────────
    # Search base_dir first, then llm_probe (covers EdgeLLM split layout).
    def _find_cfg(name: str) -> Optional[Path]:
        for d in (base_dir, llm_probe):
            p = d / name
            if p.exists():
                return p
        return None

    config_path     = _find_cfg("config.json")
    generation_path = _find_cfg("generation_config.json")
    tokenizer_path  = _find_cfg("tokenizer_config.json")
    genai_path      = _find_cfg("genai_config.json")

    config          = load_json_file(config_path)     if config_path     else {}
    generation_config = load_json_file(generation_path) if generation_path else None
    tokenizer_config  = load_json_file(tokenizer_path)  if tokenizer_path  else {}
    genai_config    = load_json_file(genai_path)      if genai_path      else {}
    genai_model     = genai_config.get("model", {})
    genai_decoder   = genai_model.get("decoder", {})
    genai_search    = genai_config.get("search", {})

    # EdgeLLM config.json uses a flat structure with "model" (type name) instead
    # of the HF nested "model_type".  Detect it by the "edgellm_version" key.
    is_edgellm = "edgellm_version" in config or "engine_role" in config

    # Model info — prefer config.json, fall back to genai_config
    model_name = get_model_name(base_dir)
    model_type = (config.get("model_type")
                  or (config.get("model") if is_edgellm else None)
                  or genai_model.get("type", "unknown"))
    task = infer_task(config)
    # Also detect VLM from genai_config model type when config.json is absent
    # e.g. Qwen3-VL sets "type": "qwen3_vl" in genai_config but has no config.json
    if task != "vlm" and "vl" in genai_model.get("type", "").lower():
        task = "vlm"

    # Token IDs: config.json → generation_config.json → genai_config.json → default
    def _tok(key: str, default: Any) -> Any:
        for src in (generation_config or {}, config, genai_model):
            if key in src and src[key] is not None:
                return src[key]
        return default

    bos_token_id   = _tok("bos_token_id", 1)
    eos_token_id   = _tok("eos_token_id", [2])
    pad_token_id   = _tok("pad_token_id", 0)
    image_token_id = config.get("image_token_id") or genai_model.get("image_token_id")

    # Fallback: scan tokenizer added_tokens_decoder for an image-pad token
    # (needed when config.json is absent, e.g. Qwen3-VL)
    if image_token_id is None:
        added = tokenizer_config.get("added_tokens_decoder", {})
        for tok_id_str, tok_info in added.items():
            content = tok_info.get("content", "") if isinstance(tok_info, dict) else str(tok_info)
            if "image_pad" in content.lower() or (
                "image" in content.lower() and "pad" in content.lower()
            ):
                image_token_id = int(tok_id_str)
                break

    # Ensure eos_token_id is a list
    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]
    elif eos_token_id is None:
        eos_token_id = [bos_token_id] if bos_token_id is not None else [2]

    # Model section
    model_section = {
        "name": model_name,
        "task": task,
        "model_type": model_type,
        "eos_token_id": eos_token_id,
    }
    if image_token_id is not None:
        model_section["image_token_id"] = image_token_id
    # Add optional token IDs if present
    if bos_token_id is not None:
        model_section["bos_token_id"] = bos_token_id
    if pad_token_id is not None:
        model_section["pad_token_id"] = pad_token_id

    # Resolve probe directories (already computed above during layout detection)

    def _file_field(subdir_var: Optional[str], filename: str) -> str:
        """Return the file field value, using ${var} prefix when split dirs are used."""
        if subdir_var:
            return f"${{{subdir_var}}}/{filename}"
        return filename

    def _has_external_data(probe: Path, onnx_file: str) -> bool:
        """Return True if any .data file exists alongside the ONNX file."""
        return (probe / (onnx_file + ".data")).exists() or any(
            f.suffix == ".data" for f in probe.iterdir() if f.is_file()
        )

    # Components - check for actual ONNX files to determine what components exist
    components = {}

    # Vision encoder (if vision model) — also check sibling visual/ for EdgeLLM
    # Map model_type → preprocessors/<name>.py (centralized, one file per family)
    _preprocessor_map = {
        "smolvlm":  "smolvlm",
        "qwen2_vl": "qwen_vl",
        "qwen3_vl": "qwen_vl",
    }
    _ve_preprocessor = _preprocessor_map.get(model_type.lower())
    if _ve_preprocessor is None:
        for key, val in _preprocessor_map.items():
            if key in model_type.lower():
                _ve_preprocessor = val
                break

    _visual_var = "visual" if (visual_dir and visual_probe != base_dir) else None
    if "vision_config" in config or image_token_id is not None or task == "vlm" or visual_probe.is_dir():
        for ve_name in ("vision_encoder.onnx", "vision_model.onnx", "vision.onnx"):
            if (visual_probe / ve_name).exists():
                ve_comp: Dict[str, Any] = {
                    "file": _file_field(_visual_var, ve_name),
                    "external_data": _has_external_data(visual_probe, ve_name),
                }
                if _ve_preprocessor:
                    ve_comp["preprocessor"] = _ve_preprocessor
                components["vision_encoder"] = ve_comp
                task = "vlm"
                break

    # embed_tokens — ONNX file takes priority; safetensors is the EdgeLLM format
    if (llm_probe / "embed_tokens.onnx").exists():
        components["embed_tokens"] = {
            "file": _file_field("llm" if llm_dir else None, "embed_tokens.onnx"),
            "external_data": _has_external_data(llm_probe, "embed_tokens.onnx"),
        }
        has_separate_embed = True
    elif (llm_probe / "embedding.onnx").exists():
        components["embed_tokens"] = {
            "file": _file_field("llm" if llm_dir else None, "embedding.onnx"),
            "external_data": _has_external_data(llm_probe, "embedding.onnx"),
        }
        has_separate_embed = True
    elif (llm_probe / "embedding.safetensors").exists():
        components["embed_tokens"] = {
            "file": _file_field("llm" if llm_dir else None, "embedding.safetensors"),
            "format": "safetensors",
        }
        has_separate_embed = True
    else:
        has_separate_embed = False

    # Decoder — model_gqa.onnx (EdgeLLM GQA-optimised) preferred over generic names
    decoder_candidates = [
        "model_gqa.onnx",
        "decoder_model_merged.onnx",
        "decoder_model.onnx",
        "model.onnx",
        "decoder.onnx",
    ]

    decoder_file = None
    for candidate in decoder_candidates:
        if (llm_probe / candidate).exists():
            decoder_file = candidate
            break

    if decoder_file is None:
        decoder_file = "decoder_model_merged.onnx"

    decoder_config = {
        "file": _file_field("llm" if llm_dir else None, decoder_file),
        "external_data": _has_external_data(llm_probe, decoder_file),
    }
    
    # KV cache — read from text_config (HF), EdgeLLM flat config, or genai_decoder
    text_config = config.get("text_config", {})
    kv_num_layers  = (text_config.get("num_hidden_layers")
                      or config.get("num_hidden_layers")        # EdgeLLM flat
                      or genai_decoder.get("num_hidden_layers", 32))
    kv_num_heads   = (text_config.get("num_key_value_heads")
                      or config.get("num_key_value_heads")      # EdgeLLM flat
                      or genai_decoder.get("num_key_value_heads")
                      or text_config.get("num_attention_heads")
                      or genai_decoder.get("num_attention_heads", 32))
    kv_head_dim    = (text_config.get("head_dim")
                      or config.get("head_dim")                 # EdgeLLM flat
                      or genai_decoder.get("head_size")
                      or (text_config.get("hidden_size", 4096)
                          // max(text_config.get("num_attention_heads", 32), 1)))

    # KV dtype — EdgeLLM uses "fp16"/"fp32" shorthand.
    # torch_dtype from HF config may be "bfloat16"; ONNX does not support bfloat16
    # so we treat it as float32 (the default ONNX export dtype).
    _raw_dtype = (config.get("kv_cache_dtype", "")
                  or text_config.get("torch_dtype", "float32"))
    _dtype_map = {"fp16": "float16", "fp32": "float32", "bfloat16": "float32", "bf16": "float32"}
    kv_dtype = _dtype_map.get(_raw_dtype, _raw_dtype) or "float32"

    # KV name patterns — derive from genai_decoder inputs/outputs if present
    gi = genai_decoder.get("inputs", {})
    go = genai_decoder.get("outputs", {})
    # genai uses %d format; convert to {i}
    def _pat(raw: str, default: str) -> str:
        return raw.replace("%d", "{i}") if raw else default

    kv_cfg = {
        "num_layers":   kv_num_layers,
        "num_kv_heads": kv_num_heads,
        "head_dim":     kv_head_dim,
        "dtype":        kv_dtype,
        "input_key_pattern":    _pat(gi.get("past_key_names",   ""), "past_key_values.{i}.key"),
        "input_value_pattern":  _pat(gi.get("past_value_names", ""), "past_key_values.{i}.value"),
        "output_key_pattern":   _pat(go.get("present_key_names",   ""), "present.{i}.key"),
        "output_value_pattern": _pat(go.get("present_value_names", ""), "present.{i}.value"),
    }
    decoder_config["kv_cache"] = kv_cfg

    # Propagate activation dtype to safetensors embed_tokens so the script
    # casts the weight to the correct dtype (float16 for EdgeLLM models).
    if "embed_tokens" in components and components["embed_tokens"].get("format") == "safetensors":
        if kv_dtype and kv_dtype != "float32":
            components["embed_tokens"]["dtype"] = kv_dtype

    # Position IDs
    position_ids_config = {}
    rope_params = text_config.get("rope_parameters", {})
    mrope_section = rope_params.get("mrope_section") if rope_params else None
    if mrope_section:
        position_ids_config = {"mode": "mrope_sections_first", "mrope_sections": mrope_section}
    elif model_type == "qwen3_vl":
        position_ids_config = {"mode": "mrope_sections_first", "mrope_sections": [24, 20, 20]}
    else:
        position_ids_config = {"mode": "standard"}
    decoder_config["position_ids"] = position_ids_config

    # EdgeLLM GQA model: document the non-standard decoder interface so the
    # inference script doesn't rely solely on ONNX introspection.
    if is_edgellm:
        # seqlens_k + total_sequence_length replace attention_mask
        decoder_config["attention_scheme"] = "seqlens_k"
        # In-graph Gather: logits shape is [batch,1,vocab] not [batch,seq,vocab]
        decoder_config["logits_selection"] = "last_token_gather"

    components["decoder"] = decoder_config

    # Pipeline
    is_vlm = "vision_encoder" in components
    has_embed = "embed_tokens" in components

    execution_order = []
    if is_vlm:
        execution_order.append("vision_encoder")
    if has_embed:
        execution_order.append("embed_tokens")
    execution_order.append("decoder")

    # Full ordered stages list — describes every processing step including
    # non-neural steps (tokenize, merge, sample, detokenize).
    stages = []
    stages.append({
        "name": "tokenize",
        "type": "tokenize",
        "run_phase": "prefill",
    })
    if is_vlm:
        stages.append({
            "name": "vision_encode",
            "type": "component",
            "component": "vision_encoder",
            "run_when": "has_image",
            "run_phase": "prefill",
        })
    if has_embed:
        stages.append({
            "name": "embed",
            "type": "component",
            "component": "embed_tokens",
            "run_phase": "both",
        })
    if is_vlm:
        stages.append({
            "name": "merge",
            "type": "merge_multimodal",
            "run_when": "has_image",
            "run_phase": "prefill",
        })
    stages.append({
        "name": "decode",
        "type": "component",
        "component": "decoder",
        "run_phase": "both",
    })
    stages.append({
        "name": "sample",
        "type": "sample",
        "run_phase": "both",
    })
    stages.append({
        "name": "detokenize",
        "type": "detokenize",
        "run_phase": "both",
    })

    pipeline = {
        "execution_order": execution_order,
        "stages": stages,
    }
    if is_vlm:
        pipeline["vision_encoder"] = {"run_when": "has_image"}

    # Prompt format
    prompt_format = {
        "use_hf_apply_chat_template": True,
        "add_generation_prompt": True,
    }

    # Image placeholder
    image_placeholder = "<image>"
    if image_token_id is not None:
        added = tokenizer_config.get("added_tokens_decoder", {})
        for v in added.values():
            tok = v.get("content", "") if isinstance(v, dict) else str(v)
            if "image" in tok.lower() and "pad" in tok.lower():
                image_placeholder = tok
                break
        if image_placeholder == "<image>":
            image_placeholder = "<|image_pad|>"
    prompt_format["image_placeholder"] = image_placeholder

    # Build fallback_template: prefer processed_chat_template.json (EdgeLLM),
    # then derive from tokenizer special tokens.
    proc_tmpl_path = base_dir / "processed_chat_template.json"
    # For split layout the file may live in the llm subdir
    if not proc_tmpl_path.exists():
        proc_tmpl_path = llm_probe / "processed_chat_template.json"

    if proc_tmpl_path.exists():
        try:
            pt = load_json_file(proc_tmpl_path)
            roles = pt.get("roles", {})
            user_r = roles.get("user", {})
            img_part = "{image_placeholder}\n" if is_vlm else ""
            gen_prompt = pt.get("generation_prompt", "<|im_start|>assistant\n")
            prompt_format["fallback_template"] = (
                user_r.get("prefix", "<|im_start|>user\n")
                + img_part
                + "{prompt}"
                + user_r.get("suffix", "<|im_end|>\n")
                + gen_prompt
            )
        except Exception:
            prompt_format["fallback_template"] = _fallback_template(tokenizer_config, model_type, is_vlm)
    else:
        prompt_format["fallback_template"] = _fallback_template(tokenizer_config, model_type, is_vlm)

    # Generation parameters — prefer generation_config.json, then genai search section
    def _gen(key: str, gc_key: str, default: Any) -> Any:
        if generation_config and gc_key in generation_config:
            return generation_config[gc_key]
        if gc_key in genai_search:
            return genai_search[gc_key]
        return default

    # max_new_tokens — do NOT use max_length (that is the context window).
    # Look for an explicit max_new_tokens key first, else use a sensible default.
    max_new_tokens = (
        (generation_config or {}).get("max_new_tokens")
        or genai_search.get("max_new_tokens")
        or 512
    )
    generation = {
        "max_new_tokens":     max_new_tokens,
        "do_sample":          _gen("do_sample",           "do_sample",           True),
        "temperature":        _gen("temperature",         "temperature",         0.7),
        "top_k":              _gen("top_k",               "top_k",               20),
        "top_p":              _gen("top_p",               "top_p",               0.8),
        "repetition_penalty": _gen("repetition_penalty",  "repetition_penalty",  1.0),
    }

    # Runtime
    runtime = {
        "provider_priority": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "session_options": {
            "graph_optimization_level": "ORT_ENABLE_ALL"
        }
    }

    # Assemble final config
    model_zoo_config: Dict[str, Any] = {"model_zoo_version": "1.0"}
    model_zoo_config["model"] = model_section

    # paths + tokenizer sections — only emitted when split dirs are requested
    if visual_dir or llm_dir:
        paths_section: Dict[str, str] = {}
        if visual_dir:
            paths_section["visual"] = visual_dir
        if llm_dir:
            paths_section["llm"] = llm_dir
        model_zoo_config["paths"] = paths_section
        if llm_dir:
            model_zoo_config["tokenizer"] = {"dir": "${llm}"}

    model_zoo_config["components"]   = components
    model_zoo_config["pipeline"]     = pipeline
    model_zoo_config["prompt_format"] = prompt_format
    model_zoo_config["generation"]   = generation
    model_zoo_config["runtime"]      = runtime

    return model_zoo_config


def main():
    parser = argparse.ArgumentParser(
        description="Generate infer_config.json from HuggingFace model repository",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Saves infer_config.json inside the model directory
  python generate_infer_config.py -m models/Qwen3-0.6B/int4/

  # Save to a custom output directory instead
  python generate_infer_config.py -m models/Qwen3-0.6B/int4/ -o ./configs/

  # Override model name
  python generate_infer_config.py -m ./model_dir --model-name "MyModel"
        """
    )
    parser.add_argument(
        "-m", "--model",
        required=True,
        help="Path to HuggingFace model directory or config.json file"
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output directory (default: same directory as the model)"
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Explicit model name (optional, defaults to directory name or config)"
    )
    parser.add_argument(
        "--onnx-prefix",
        default="",
        help="Prefix for ONNX filenames (e.g., 'quantized_' for 'quantized_vision_encoder.onnx')"
    )
    parser.add_argument(
        "--visual-dir",
        default=None,
        help="Subdirectory for vision components (e.g. 'visual'). "
             "Enables split layout: adds a paths section and uses ${visual}/… in file fields."
    )
    parser.add_argument(
        "--llm-dir",
        default=None,
        help="Subdirectory for LLM components and tokenizer (e.g. 'llm'). "
             "Enables split layout: adds a paths section and uses ${llm}/… in file fields."
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model path does not exist: {model_path}")
        return 1

    output_dir = Path(args.output) if args.output else (
        model_path if model_path.is_dir() else model_path.parent
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate config
    config = build_model_zoo_config(
        model_path,
        visual_dir=args.visual_dir,
        llm_dir=args.llm_dir,
    )

    # Override model name if provided
    if args.model_name:
        config["model"]["name"] = args.model_name

    # Adjust ONNX filenames if prefix provided.
    # Preserve any ${var}/ dir prefix already in the file field.
    if args.onnx_prefix:
        import re
        for comp in config["components"].values():
            if "file" in comp:
                m = re.match(r'^(\$\{[^}]+\}/)(.+)$', comp["file"])
                if m:
                    comp["file"] = m.group(1) + args.onnx_prefix + m.group(2)
                else:
                    comp["file"] = args.onnx_prefix + comp["file"]

    output_file = output_dir / "infer_config.json"

    with open(output_file, 'w') as f:
        json.dump(config, f, indent=2)

    print(f"✅ Generated infer_config.json at: {output_file}")
    return 0


if __name__ == "__main__":
    exit(main())
