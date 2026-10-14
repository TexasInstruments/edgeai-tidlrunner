"""
ModelZooConfig — loads and exposes fields from an infer_config.json file.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional


class ModelZooConfig:
    """Load and validate an infer_config.json file."""

    SUPPORTED_VERSIONS = {"1.0"}

    def __init__(self, config_path: str):
        p = Path(config_path).resolve()
        if p.is_dir():
            direct = p / "infer_config.json"
            llm_sub = p / "llm" / "infer_config.json"
            if direct.exists():
                p = direct
            elif llm_sub.exists():
                p = llm_sub
            else:
                raise FileNotFoundError(
                    f"No infer_config.json found in {p} or {p / 'llm'}"
                )
        self.config_path = p
        self.model_dir = self.config_path.parent

        with open(self.config_path) as f:
            self._raw = json.load(f)

        version = self._raw.get("model_zoo_version", "1.0")
        if version not in self.SUPPORTED_VERSIONS:
            raise ValueError(
                f"Unsupported model_zoo_version '{version}'. "
                f"Supported: {self.SUPPORTED_VERSIONS}"
            )

        self.model         = self._raw["model"]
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
                "custom": { "paths": {"visual": "/abs/visual", "llm": "/abs/llm"},
                             "tokenizer": {"dir": "/abs/llm"} }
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
        stage = self._stage_for_component(name)
        if stage:
            return stage.get("run_when", "always")
        return self.pipeline.get(name, {}).get("run_when", "always")

    def component_run_phase(self, name: str) -> str:
        return self._stage_for_component(name).get("run_phase", "both")

    def component_run_frequency(self, name: str) -> Optional[Dict]:
        return self._stage_for_component(name).get("run_frequency")
