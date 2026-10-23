"""
Centralized pipeline config store for LLM / VLM models.

Pipeline configs are kept here — one JSON file per model family — so users
never need to run generate_pipeline_config.py manually.  At runtime the
correct config is selected based on the model's `config.json` → model_type.

Resolution priority (PipelineConfigResolver.resolve):
  1. Explicit path passed by the user (lm_pipeline_config in YAML)
  2. Central store: pipeline_configs/<model_type>.json
  3. pipeline_config.json next to the model files (legacy / custom models)
  4. Auto-generated from ONNX file structure (fallback)
"""

import json
from pathlib import Path
from typing import Optional


_CONFIGS_DIR = Path(__file__).parent


class PipelineConfigResolver:
    """Resolve the correct pipeline_config.json for a given model directory."""

    # Maps detected model_type strings to the JSON file name in this directory.
    # Multiple model_type aliases can map to the same file.
    _MODEL_TYPE_MAP = {
        # LLM (text-only)
        "qwen3":         "qwen3.json",       # Qwen3 LLM (EdgeLLM nvfp4 / fp16)
        "qwen3_text":    "qwen3.json",
        # VLM (vision-language)
        "qwen3_vl":      "qwen3_vl.json",
        "qwen3_vl_text": "qwen3_vl.json",   # EdgeLLM variant
        "qwen2_vl":      "qwen2_vl.json",
        "qwen2.5-vl":    "qwen2_vl.json",
        "smolvlm":       "smolvlm.json",
        "smolvlm2":      "smolvlm.json",
    }

    @classmethod
    def resolve(cls, model_dir: Path, explicit_path: Optional[str] = None) -> str:
        """Return the path to the pipeline_config.json to use.

        Resolution order:
          1. Explicit path from YAML (``session.lm_pipeline_config``)
          2. Central store: pipeline_configs/<model_type>.json

        If no config is found, raises RuntimeError with instructions to run
        generate_pipeline_config.py.

        Args:
            model_dir:     Path to the model directory.
            explicit_path: If set, used directly (highest priority).

        Returns:
            Absolute path string to a pipeline_config.json file.
        """
        # Priority 1: user-provided explicit path
        if explicit_path:
            return explicit_path

        model_dir = Path(model_dir).resolve()

        # Priority 2: pipeline_config.json in the model directory
        # (model-specific generated config always beats the generic central template)
        for candidate in [
            model_dir / 'pipeline_config.json',
            model_dir / 'llm' / 'pipeline_config.json',
        ]:
            if candidate.exists():
                print(f'[PipelineConfig] found in model directory: {candidate.name}')
                return str(candidate)

        # Priority 3: central store template — validate it against the model directory.
        # If the template's decoder file is missing, auto-regenerate into the model dir.
        model_type = cls._read_model_type(model_dir)
        if model_type:
            json_name = cls._MODEL_TYPE_MAP.get(model_type.lower())
            if json_name:
                central = _CONFIGS_DIR / json_name
                if central.exists():
                    if cls._validate_config(central, model_dir):
                        print(f'[PipelineConfig] central template valid: {json_name}')
                        return str(central)
                    # Template has wrong filenames for this model — auto-regenerate
                    print(f'[PipelineConfig] central template has missing files, '
                          f'auto-regenerating for {model_dir.name}...')
                    generated = cls._auto_generate(model_dir)
                    if generated:
                        return generated

        # No config found — guide the user to generate one
        _generate_script = _CONFIGS_DIR / 'generate_pipeline_config.py'
        raise RuntimeError(
            f"\nNo pipeline config found for model: {model_dir}\n"
            f"  Detected model_type: {model_type or 'unknown'}\n\n"
            f"Run the generator to create a model-specific config:\n\n"
            f"  python {_generate_script} -m {model_dir}\n\n"
            f"This will save pipeline_config.json into the model directory."
        )

    @classmethod
    def _validate_config(cls, config_path: Path, model_dir: Path) -> bool:
        """Return True if all component files in the config exist in model_dir."""
        try:
            with open(config_path) as f:
                cfg = json.load(f)
            components = cfg.get('components', {})
            paths_map = cfg.get('paths', {})

            # Resolve a path entry against model_dir (handles ${model_dir} and relative)
            def _resolve(file_str: str) -> Path:
                resolved = file_str.replace('${model_dir}', str(model_dir))
                for key, val in paths_map.items():
                    abs_val = val if Path(val).is_absolute() else str(model_dir / val)
                    resolved = resolved.replace(f'${{{key}}}', abs_val)
                p = Path(resolved)
                return p if p.is_absolute() else model_dir / p

            for name, comp in components.items():
                file_str = comp.get('file', '')
                fmt = comp.get('format', '')
                if fmt == 'safetensors':
                    continue   # safetensors weights are loaded differently
                if file_str and not _resolve(file_str).exists():
                    return False
            return True
        except Exception:
            return False

    @classmethod
    def _auto_generate(cls, model_dir: Path) -> Optional[str]:
        """Auto-generate pipeline_config.json in the model directory."""
        try:
            import sys
            cfg_dir = str(_CONFIGS_DIR)
            if cfg_dir not in sys.path:
                sys.path.insert(0, cfg_dir)
            from generate_pipeline_config import build_pipeline_config, detect_layout
            llm_dir, visual_dir, embedding_dir = detect_layout(model_dir)
            cfg = build_pipeline_config(
                model_dir, llm_dir=llm_dir, visual_dir=visual_dir, embedding_dir=embedding_dir
            )
            output = model_dir / 'pipeline_config.json'
            with open(output, 'w') as f:
                json.dump(cfg, f, indent=2)
            print(f'[PipelineConfig] auto-generated: {output}')
            return str(output)
        except Exception as e:
            print(f'[PipelineConfig] auto-generation failed: {e}')
            return None

    @classmethod
    def _read_model_type(cls, model_dir: Path) -> Optional[str]:
        """Read model_type from config.json or genai_config.json."""

        def _load(path: Path) -> dict:
            try:
                if path.exists():
                    with open(path) as f:
                        return json.load(f)
            except Exception:
                pass
            return {}

        # EdgeLLM: config.json may be in model_dir directly (when model_dir IS the llm/ subdir)
        # or in a llm/ subdir (when model_dir is the model root with split layout)
        for search in (model_dir, model_dir / 'llm'):
            edgellm_cfg = _load(search / 'config.json')
            if 'edgellm_version' in edgellm_cfg or 'engine_role' in edgellm_cfg:
                model_type = edgellm_cfg.get('model', '')
                if model_type:
                    return model_type

        # Standard HF config.json
        hf_cfg = _load(model_dir / 'config.json')
        if hf_cfg.get('model_type'):
            return hf_cfg['model_type']

        # genai_config.json fallback
        for search_dir in (model_dir, model_dir / 'llm'):
            genai = _load(search_dir / 'genai_config.json')
            t = genai.get('model', {}).get('type', '')
            if t:
                return t

        return None

