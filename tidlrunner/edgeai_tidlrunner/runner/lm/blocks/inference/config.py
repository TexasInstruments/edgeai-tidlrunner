"""
ModelZooConfig — loads and exposes fields from a pipeline_config.json file.

pipeline_config.json is a minimal config that contains only what cannot be
derived from ONNX introspection or the tokenizer:
  • Component ONNX file names and the preprocessor name for the vision encoder
  • Pipeline execution order and stage definitions
  • Decoder export-specific flags (position_ids.mode, attention_scheme, logits_selection)
  • Provider priority

KV cache structure (num_layers, num_kv_heads, head_dim, dtype, name patterns)
and token IDs (eos, image) are filled in at runtime via patch_from_onnx() and
patch_token_ids_from_files() after the ONNX sessions and tokenizer are loaded.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional


class ModelZooConfig:
    """Load and validate a pipeline_config.json file."""

    SUPPORTED_VERSIONS = {"1.0"}

    def __init__(self, config_path: str, model_dir: Optional[str] = None):
        """Load a pipeline_config.json file.

        Args:
            config_path: Path to the pipeline_config.json file or model directory.
            model_dir:   Override the model directory used for ${model_dir} path
                         interpolation.  Required when using a central config from
                         pipeline_configs/ that is not co-located with the model.
        """
        p = Path(config_path).resolve()
        if p.is_dir():
            # Check model dir directly, then llm/ subdir (EdgeLLM split layout)
            candidates = [
                p / "pipeline_config.json",
                p / "llm" / "pipeline_config.json",
            ]
            for candidate in candidates:
                if candidate.exists():
                    p = candidate
                    break
            else:
                raise FileNotFoundError(
                    f"No pipeline_config.json found in {p} or {p / 'llm'}"
                )
        self.config_path = p
        # model_dir_override allows central configs (stored outside the model dir)
        # to resolve ${model_dir} against the user's actual model directory.
        self.model_dir = Path(model_dir).resolve() if model_dir else self.config_path.parent

        with open(self.config_path) as f:
            self._raw = json.load(f)

        version = self._raw.get("pipeline_version", "1.0")
        if version not in self.SUPPORTED_VERSIONS:
            raise ValueError(
                f"Unsupported pipeline_version '{version}'. Supported: {self.SUPPORTED_VERSIONS}"
            )

        self.model         = self._raw.get("model", {})
        self.components    = self._raw["components"]
        self.pipeline      = self._raw["pipeline"]
        self.preprocessing = self._raw.get("preprocessing", {})
        self.prompt_format = self._raw.get("prompt_format", {})
        self.generation    = self._raw.get("generation", {})
        self.runtime       = self._raw.get("runtime", {})

    # ---- model-level accessors ----

    @property
    def task(self) -> str:
        return self.model.get("task", "llm")

    # ---- VLA accessors (model.vla_config) ----

    @property
    def vla_config(self) -> Dict:
        return self.model.get("vla_config", {})

    @property
    def action_dim(self) -> int:
        return self.vla_config["action_dim"]

    @property
    def chunk_size(self) -> int:
        return self.vla_config["chunk_size"]

    @property
    def max_action_dim(self) -> int:
        return self.vla_config["max_action_dim"]

    @property
    def num_denoise_steps(self) -> int:
        return self.vla_config["num_denoise_steps"]

    @property
    def tokenizer_max_length(self) -> int:
        return self.vla_config["tokenizer_max_length"]

    @property
    def component_names(self) -> List[str]:
        return self.pipeline.get("execution_order", list(self.components.keys()))

    @property
    def text_config(self) -> Dict:
        return self.model.get("text_config", {})

    @property
    def image_token_id(self) -> Optional[int]:
        return self.model.get("image_token_id")

    @property
    def eos_token_ids(self) -> List[int]:
        eos = self.model.get("eos_token_id", [])
        return eos if isinstance(eos, list) else [eos]

    # ---- decoder / KV cache accessors ----

    @property
    def num_layers(self) -> int:
        kv = self.components.get("decoder", {}).get("kv_cache", {})
        return kv.get("num_layers") or self.text_config.get("num_hidden_layers", 28)

    @property
    def num_kv_heads(self) -> int:
        kv = self.components.get("decoder", {}).get("kv_cache", {})
        return kv.get("num_kv_heads") or self.text_config.get("num_key_value_heads", 8)

    @property
    def head_dim(self) -> int:
        kv = self.components.get("decoder", {}).get("kv_cache", {})
        return kv.get("head_dim") or self.text_config.get("head_dim", 128)

    @property
    def kv_dtype(self) -> str:
        return self.components.get("decoder", {}).get("kv_cache", {}).get("dtype", "float32")

    @property
    def kv_input_key_pattern(self) -> str:
        return self.components.get("decoder", {}).get("kv_cache", {}).get(
            "input_key_pattern", "past_key_values.{i}.key"
        )

    @property
    def kv_input_value_pattern(self) -> str:
        return self.components.get("decoder", {}).get("kv_cache", {}).get(
            "input_value_pattern", "past_key_values.{i}.value"
        )

    @property
    def kv_output_key_pattern(self) -> str:
        return self.components.get("decoder", {}).get("kv_cache", {}).get(
            "output_key_pattern", "present.{i}.key"
        )

    @property
    def kv_output_value_pattern(self) -> str:
        return self.components.get("decoder", {}).get("kv_cache", {}).get(
            "output_value_pattern", "present.{i}.value"
        )

    @property
    def attention_scheme(self) -> str:
        """'standard' (attention_mask) or 'seqlens_k' (EdgeLLM GQA style)."""
        return self.components.get("decoder", {}).get("attention_scheme", "standard")

    @property
    def logits_selection(self) -> str:
        """'full_seq' (standard) or 'last_token_gather' (EdgeLLM: logits already gathered)."""
        return self.components.get("decoder", {}).get("logits_selection", "full_seq")

    def position_ids_config(self) -> Dict:
        return self.components.get("decoder", {}).get("position_ids", {})

    # ---- layout + path resolution ----

    @property
    def _active_layout(self) -> Dict:
        """
        Return the active layout dict from layouts[layout], or {} if unused.

        Configs may define multiple named layout profiles under ``layouts`` and
        select one with the ``layout`` key:

            "layout": "split",
            "layouts": {
                "flat":   { "paths": {"visual": ".", "llm": "."},
                             "tokenizer": {"dir": "${model_dir}"} },
                "split":  { "paths": {"visual": "visual", "llm": "llm"},
                             "tokenizer": {"dir": "${llm}"} },
            }
        """
        layout_name = self._raw.get("layout")
        if layout_name:
            return self._raw.get("layouts", {}).get(layout_name, {})
        return {}

    @property
    def paths(self) -> Dict:
        layout = self._active_layout
        return layout.get("paths", {}) if layout else self._raw.get("paths", {})

    def _interpolate(self, template: str) -> str:
        """Expand ${model_dir} and user-defined ${paths.*} variables."""
        variables: Dict[str, str] = {"model_dir": str(self.model_dir)}
        for key, value in self.paths.items():
            resolved = value if Path(value).is_absolute() else str(self.model_dir / value)
            variables[key] = resolved
        for key, value in variables.items():
            template = template.replace(f"${{{key}}}", value)
        return template

    def component_file(self, name: str) -> Path:
        comp = self.components[name]
        resolved = self._interpolate(comp["file"])
        path = Path(resolved)
        return path if path.is_absolute() else self.model_dir / path

    @property
    def tokenizer_dir(self) -> Path:
        """Directory containing tokenizer/processor files. Defaults to model_dir."""
        layout = self._active_layout
        if layout and "tokenizer" in layout:
            dir_str = layout["tokenizer"].get("dir", "${model_dir}")
        else:
            dir_str = self._raw.get("tokenizer", {}).get("dir", "${model_dir}")
        resolved = self._interpolate(dir_str)
        path = Path(resolved)
        return path if path.is_absolute() else self.model_dir / path

    def component_has_external_data(self, name: str) -> bool:
        return self.components[name].get("external_data", False)

    # ---- pipeline stage helpers ----

    @property
    def pipeline_stages(self) -> List[Dict]:
        return self.pipeline.get("stages", [])

    def _stage_for_component(self, name: str) -> Dict:
        for stage in self.pipeline_stages:
            if stage.get("type") == "component" and stage.get("component") == name:
                return stage
        return {}

    def component_run_when(self, name: str) -> str:
        # Priority: stage entry → component definition → legacy pipeline[name] → "always"
        stage = self._stage_for_component(name)
        if stage and "run_when" in stage:
            return stage["run_when"]
        comp_entry = self.components.get(name, {})
        if "run_when" in comp_entry:
            return comp_entry["run_when"]
        return self.pipeline.get(name, {}).get("run_when", "always")

    def component_run_phase(self, name: str) -> str:
        return self._stage_for_component(name).get("run_phase", "both")

    def component_run_frequency(self, name: str) -> Optional[Dict]:
        return self._stage_for_component(name).get("run_frequency")

    # ---- runtime patching -------------------------------------------------------
    # KV cache structure and token IDs are not stored in pipeline_config.json —
    # they are derived at runtime and injected here so the rest of the inference
    # pipeline can read them from cfg as usual.

    def patch_from_onnx(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        kv_dtype: str,
        in_key_pat: str,
        in_val_pat: str,
        out_key_pat: str,
        out_val_pat: str,
    ) -> None:
        """
        Fill in KV cache parameters derived from ONNX decoder introspection.
        Uses setdefault — values already present in pipeline_config are never overwritten.
        """
        decoder = self._raw["components"].setdefault("decoder", {})
        kv = decoder.setdefault("kv_cache", {})
        kv.setdefault("num_layers",          num_layers)
        kv.setdefault("num_kv_heads",        num_kv_heads)
        kv.setdefault("head_dim",            head_dim)
        kv.setdefault("dtype",               kv_dtype)
        kv.setdefault("input_key_pattern",   in_key_pat)
        kv.setdefault("input_value_pattern", in_val_pat)
        kv.setdefault("output_key_pattern",  out_key_pat)
        kv.setdefault("output_value_pattern",out_val_pat)
        self.components = self._raw["components"]

    def patch_token_ids_from_files(self) -> None:
        """
        Fill in eos_token_id and image_token_id from model config files when
        they are absent from pipeline_config.json.
        Called after the tokenizer is loaded.
        """
        model = self._raw.setdefault("model", {})

        def _load(path: Path) -> Dict:
            try:
                if path.exists():
                    with open(path) as f:
                        return json.load(f)
            except Exception:
                pass
            return {}

        search_dirs = list({self.model_dir, self.tokenizer_dir})

        # eos_token_id
        if not model.get("eos_token_id"):
            for d in search_dirs:
                hf_cfg = _load(d / "config.json")
                eos = hf_cfg.get("eos_token_id")
                # Some models (e.g. Qwen3-VL) store eos_token_id under text_config
                if eos is None:
                    eos = hf_cfg.get("text_config", {}).get("eos_token_id")
                if eos is None:
                    genai = _load(d / "genai_config.json")
                    eos = genai.get("model", {}).get("eos_token_id")
                if eos is not None:
                    model["eos_token_id"] = eos if isinstance(eos, list) else [eos]
                    break

        # image_token_id (VLM only)
        if not model.get("image_token_id") and "vision_encoder" in self.components:
            for d in search_dirs:
                img_id = (_load(d / "config.json").get("image_token_id")
                          or _load(d / "genai_config.json").get("model", {}).get("image_token_id"))
                if img_id is not None:
                    model["image_token_id"] = img_id
                    break
            # Fallback: scan tokenizer_config added_tokens_decoder
            if not model.get("image_token_id"):
                for d in search_dirs:
                    added = _load(d / "tokenizer_config.json").get("added_tokens_decoder", {})
                    for tok_id_str, info in added.items():
                        content = info.get("content", "") if isinstance(info, dict) else str(info)
                        if "image_pad" in content.lower() or (
                            "image" in content.lower() and "pad" in content.lower()
                        ):
                            model["image_token_id"] = int(tok_id_str)
                            break
                    if model.get("image_token_id"):
                        break

        self.model = model
