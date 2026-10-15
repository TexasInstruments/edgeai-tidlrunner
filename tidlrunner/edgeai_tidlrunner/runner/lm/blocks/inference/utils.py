"""
Inference utilities — image preprocessing, prompt formatting, KV cache,
position IDs, token sampling.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .config import ModelZooConfig


# ---------------------------------------------------------------------------
# ImagePreprocessor
# ---------------------------------------------------------------------------

class ImagePreprocessor:
    """
    Selects and runs the correct image preprocessor for a VLM.

    Priority:
      1. AutoProcessor (joint text+image; returns input_ids + pixel tensors)
      2. Per-model plugin from blocks/preprocess/<name>.py (pure-NumPy fallback)

    Raises RuntimeError if neither is available.
    """

    def __init__(self, processor, preprocess_plugin):
        self.processor         = processor         # AutoProcessor or None
        self.preprocess_plugin = preprocess_plugin # module with preprocess_image() or None

    def preprocess(
        self,
        image: "Image.Image",
        formatted_text: str,
        model_dir: Path,
    ) -> Tuple[Optional[Any], Dict[str, Any]]:
        """
        Process an image (and optionally the associated text) ready for the vision encoder.

        Returns:
            (proc_out, ve_feed) where:
              - proc_out  : full AutoProcessor output dict (has input_ids), or None
              - ve_feed   : dict of tensors to feed directly into the vision encoder
        """
        if self.processor is not None:
            # AutoProcessor produces both input_ids and pixel tensors jointly
            try:
                proc_out = self.processor(
                    text=[formatted_text], images=[image], return_tensors="np"
                )
            except (TypeError, ValueError):
                proc_out = self.processor(
                    text=[formatted_text], images=image, return_tensors="np"
                )
            return proc_out, dict(proc_out)

        if self.preprocess_plugin is not None:
            # Pure-NumPy plugin — handles only the image; text is tokenized separately
            ve_feed = self.preprocess_plugin.preprocess_image(image, model_dir)
            return None, ve_feed

        raise RuntimeError(
            "No image preprocessor available. "
            "Install transformers with full dependencies (for AutoProcessor), or "
            "add a 'preprocessor' entry in the infer_config.json vision_encoder section."
        )


# ---------------------------------------------------------------------------
# PromptFormatter
# ---------------------------------------------------------------------------

class PromptFormatter:
    """Format prompts using the model's chat template or a fallback template."""

    def __init__(self, cfg: ModelZooConfig, tokenizer, verbose: bool = False):
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.verbose = verbose
        self.pf = cfg.prompt_format

    def format(self, prompt: str, has_image: bool) -> str:
        """Return a fully formatted prompt string ready for tokenization."""
        use_hf = self.pf.get("use_hf_apply_chat_template", True)
        add_gen_prompt = self.pf.get("add_generation_prompt", True)

        # 1. HF tokenizer apply_chat_template
        if use_hf and self.tokenizer is not None and hasattr(self.tokenizer, "apply_chat_template"):
            content: Any = (
                [{"type": "image"}, {"type": "text", "text": prompt}]
                if has_image else prompt
            )
            messages = [{"role": "user", "content": content}]
            try:
                formatted = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=add_gen_prompt,
                )
                if self.verbose:
                    print("  [PromptFormatter] HF apply_chat_template applied")
                return formatted
            except Exception as e:
                if self.verbose:
                    print(f"  [PromptFormatter] HF apply_chat_template failed ({e})")

        # 2. chat_template.jinja / chat_template.json file in tokenizer directory
        tmpl_src = self._load_template_file()
        if tmpl_src:
            formatted = self._render_jinja(tmpl_src, prompt, has_image, add_gen_prompt)
            if formatted is not None:
                return formatted

        # 3. Simple fallback_template string substitution
        fallback = self.pf.get("fallback_template", "{image_placeholder}\n{prompt}\n")
        image_placeholder = self.pf.get("image_placeholder", "<image>") if has_image else ""
        formatted = fallback.format(image_placeholder=image_placeholder, prompt=prompt)
        if self.verbose:
            print("  [PromptFormatter] fallback_template applied")
        return formatted

    def _load_template_file(self) -> Optional[str]:
        for candidate in ("chat_template.jinja", "chat_template.json"):
            cpath = self.cfg.tokenizer_dir / candidate
            if not cpath.exists():
                continue
            raw = cpath.read_text(encoding="utf-8").strip()
            if candidate.endswith(".json"):
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        return (parsed.get("default") or parsed.get("chat_template")
                                or next(iter(parsed.values()), None))
                    if isinstance(parsed, str):
                        return parsed
                except Exception:
                    return raw
            else:
                return raw
        return None

    def _render_jinja(self, tmpl_src: str, prompt: str, has_image: bool,
                      add_gen_prompt: bool) -> Optional[str]:
        try:
            from jinja2 import Environment, BaseLoader
            env = Environment(loader=BaseLoader())
            tmpl = env.from_string(tmpl_src)
            content = []
            if has_image:
                content.append({"type": "image"})
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]
            formatted = tmpl.render(
                messages=messages,
                add_generation_prompt=add_gen_prompt,
                bos_token="",
                eos_token="",
            )
            if self.verbose:
                print("  [PromptFormatter] Jinja2 template applied")
            return formatted
        except Exception as e:
            if self.verbose:
                print(f"  [PromptFormatter] Jinja2 template failed ({e}), using fallback")
            return None


# ---------------------------------------------------------------------------
# KVCacheManager
# ---------------------------------------------------------------------------

class KVCacheManager:
    """Manage KV cache tensors across generation steps."""

    def __init__(self, cfg: ModelZooConfig):
        self.cfg = cfg
        self._cache: Dict[str, np.ndarray] = {}

    def empty(self) -> Dict[str, np.ndarray]:
        """Return empty KV cache tensors (zero past_seq_len)."""
        dtype = np.float32 if self.cfg.kv_dtype == "float32" else np.float16
        cache = {}
        for i in range(self.cfg.num_layers):
            k_name = self.cfg.kv_input_key_pattern.replace("{i}", str(i))
            v_name = self.cfg.kv_input_value_pattern.replace("{i}", str(i))
            empty = np.zeros((1, self.cfg.num_kv_heads, 0, self.cfg.head_dim), dtype=dtype)
            cache[k_name] = empty
            cache[v_name] = empty
        self._cache = cache
        return cache

    def update_from_outputs(
        self,
        outputs: List[np.ndarray],
        output_names: List[str],
    ) -> Dict[str, np.ndarray]:
        """
        Extract present KV tensors from decoder outputs and remap to next-step input names.
        Falls back to positional indexing when output names don't match the pattern.
        """
        out_map = dict(zip(output_names, outputs))
        new_cache = {}
        kv_base = len(outputs) - 2 * self.cfg.num_layers  # positional fallback offset

        for i in range(self.cfg.num_layers):
            out_k = self.cfg.kv_output_key_pattern.replace("{i}", str(i))
            out_v = self.cfg.kv_output_value_pattern.replace("{i}", str(i))
            in_k  = self.cfg.kv_input_key_pattern.replace("{i}", str(i))
            in_v  = self.cfg.kv_input_value_pattern.replace("{i}", str(i))

            if out_k in out_map and out_v in out_map:
                new_cache[in_k] = out_map[out_k]
                new_cache[in_v] = out_map[out_v]
            else:
                new_cache[in_k] = outputs[kv_base + i * 2]
                new_cache[in_v] = outputs[kv_base + i * 2 + 1]

        self._cache = new_cache
        return new_cache

    @property
    def past_seq_len(self) -> int:
        k0 = self.cfg.kv_input_key_pattern.replace("{i}", "0")
        if k0 in self._cache:
            return self._cache[k0].shape[2]
        return 0

    def as_inputs(self) -> Dict[str, np.ndarray]:
        return dict(self._cache)


# ---------------------------------------------------------------------------
# PositionIDsBuilder
# ---------------------------------------------------------------------------

class PositionIDsBuilder:
    """Build position_ids tensors for standard and M-RoPE models."""

    def __init__(self, cfg: ModelZooConfig):
        pos_cfg = cfg.position_ids_config()
        self.mrope_sections_first = (pos_cfg.get("mode", "standard") == "mrope_sections_first")

    def for_prefill(self, seq_len: int) -> np.ndarray:
        pos = np.arange(seq_len, dtype=np.int64)
        if self.mrope_sections_first:
            return np.stack([pos, pos, pos], axis=0)[:, np.newaxis, :]  # [3, 1, seq_len]
        return pos.reshape(1, -1)                                        # [1, seq_len]

    def for_decode_step(self, past_len: int) -> np.ndarray:
        if self.mrope_sections_first:
            return np.full((3, 1, 1), past_len, dtype=np.int64)  # [3, 1, 1]
        return np.array([[past_len]], dtype=np.int64)              # [1, 1]


# ---------------------------------------------------------------------------
# TokenSampler
# ---------------------------------------------------------------------------

class TokenSampler:
    """Sample next token from logits with temperature, top-k, top-p, repetition penalty."""

    def __init__(self, cfg: ModelZooConfig):
        gen = cfg.generation
        self.temperature        = gen.get("temperature", 1.0)
        self.top_k              = gen.get("top_k", 50)
        self.top_p              = gen.get("top_p", 1.0)
        self.repetition_penalty = gen.get("repetition_penalty", 1.0)
        self.do_sample          = gen.get("do_sample", True)
        self.rng = np.random.default_rng()

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x))
        return e / e.sum()

    def sample(self, logits: np.ndarray, generated: List[int]) -> int:
        logits = logits.copy().astype(np.float64)

        if self.repetition_penalty != 1.0 and generated:
            for tok in set(generated):
                if logits[tok] < 0:
                    logits[tok] *= self.repetition_penalty
                else:
                    logits[tok] /= self.repetition_penalty

        if not self.do_sample:
            return int(np.argmax(logits))

        logits /= max(self.temperature, 1e-8)

        top_k = self.top_k
        if 0 < top_k < len(logits):
            top_k_idx    = np.argpartition(logits, -top_k)[-top_k:]
            top_k_logits = logits[top_k_idx]
            if self.top_p < 1.0:
                sorted_order  = np.argsort(top_k_logits)[::-1]
                sorted_logits = top_k_logits[sorted_order]
                sorted_idx    = top_k_idx[sorted_order]
                probs    = self._softmax(sorted_logits)
                cumsum   = np.cumsum(probs)
                cutoff   = min(int(np.searchsorted(cumsum, self.top_p)) + 1, len(probs))
                filtered = probs[:cutoff] / probs[:cutoff].sum()
                return int(sorted_idx[self.rng.choice(cutoff, p=filtered)])
            else:
                probs = self._softmax(top_k_logits)
                return int(top_k_idx[self.rng.choice(len(top_k_idx), p=probs)])

        elif self.top_p < 1.0:
            sorted_idx = np.argsort(logits)[::-1]
            probs  = self._softmax(logits[sorted_idx])
            cumsum = np.cumsum(probs)
            cutoff = min(int(np.searchsorted(cumsum, self.top_p)) + 1, len(probs))
            filtered = probs[:cutoff] / probs[:cutoff].sum()
            return int(sorted_idx[self.rng.choice(cutoff, p=filtered)])

        else:
            probs = self._softmax(logits)
            return int(self.rng.choice(len(probs), p=probs))
