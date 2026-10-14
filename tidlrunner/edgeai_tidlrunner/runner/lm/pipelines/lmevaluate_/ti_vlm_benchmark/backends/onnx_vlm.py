"""
lmms-eval model backend for ONNX-exported Vision-Language Models.

Registers ``OnnxVLMModel`` as ``"onnx_vlm"`` in the lmms-eval model registry.
Supports any VLM exported as:
    vision.onnx + embedding.onnx + model.onnx
with a ``genai_config.json`` describing I/O names.

Tested with: Qwen3-VL-2B

Usage
-----
    python ti_vlm_benchmark/run_eval.py \\
        --model onnx_vlm \\
        --model_args "model_dir=ti_vlm_benchmark/onnx_models/Qwen3_VL,temperature=0.0" \\
        --tasks mme --batch_size 1 --limit 10 --log_samples --output_path logs/
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import time
import re

import numpy as np
from loguru import logger
from PIL import Image
from tqdm import tqdm

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.gen_metrics import log_metrics
from lmms_eval.protocol import ChatMessages

from ti_vlm_benchmark.backends.onnx_generate import greedy_generate, merge_visual_embeddings
from ti_vlm_benchmark.backends.onnx_session import OnnxModelSessions
from edgeai_tidlrunner.runner.lm.blocks.preprocess.qwen_vl import QwenVLProcessor, compute_mrope_position_ids


def _read_model_type(model_dir: Path) -> str:
    """Read ``model_type`` from config.json to select the right processor."""
    for cfg_name in ("config.json", "tokenizer_config.json"):
        p = model_dir / cfg_name
        if p.exists():
            try:
                import json as _json
                with open(p) as f:
                    return _json.load(f).get("model_type", "")
            except Exception:
                pass
    return ""


def _select_processor(
    model_dir: Path,
    min_pixels: Optional[int],
    max_pixels: Optional[int],
    max_vision_patches: Optional[int],
):
    """Instantiate the appropriate image processor for this model architecture."""
    model_type = _read_model_type(model_dir).lower()
    # Extend this mapping when adding new architectures (e.g. llava, internvl)
    if model_type in ("qwen2_vl", "qwen3_vl", "qwen2-vl", "qwen2.5-vl") or "qwen" in model_type: ##neeed to fix this
        return QwenVLProcessor(
            str(model_dir),
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            max_vision_patches=max_vision_patches,
        )
    # Default: try Qwen processor (covers unknown / future Qwen variants)
    logger.warning(
        f"Unknown model_type '{model_type}' — defaulting to QwenVLProcessor. "
        "Add an explicit mapping in _select_processor() for other architectures."
    )
    return QwenVLProcessor(
        str(model_dir),
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        max_vision_patches=max_vision_patches,
    )


@register_model("onnx_vlm")
class OnnxVLMModel(lmms):
    """lmms-eval model backend for ONNX-exported VLMs.

    Parameters
    ----------
    model_dir : str
        Path to the directory containing ``vision.onnx``, ``embedding.onnx``,
        ``model.onnx``, ``genai_config.json``, and tokenizer files.
    execution_provider : str
        ONNXRuntime execution provider.  One of:
        ``"CUDAExecutionProvider"`` (default), ``"CPUExecutionProvider"``,
        ``"TensorrtExecutionProvider"``.
        Falls back to CPU automatically if the requested provider is unavailable
        (a warning is logged in that case).
    device_id : int
        GPU device index (used when ``execution_provider`` is CUDA/TRT).
    batch_size : int
        Number of requests processed per iteration.  Currently only 1 is
        supported (ONNX sessions are stateful per-request).
    max_new_tokens : int
        Default maximum tokens to generate.  Overridden by task ``gen_kwargs``.
    temperature : float
        Default sampling temperature.  ``0.0`` = greedy (matches HF backend
        default).  Overridden by task ``gen_kwargs``.
    top_k : int
        Top-k sampling.  ``0`` = disabled.
    top_p : float
        Nucleus sampling probability threshold.  ``1.0`` = disabled.
    system_prompt : str
        System message prepended to every conversation.
    """

    is_simple = False  # Chat model: receives ChatMessages protocol

    def __init__(
        self,
        model_dir: str,
        execution_provider: str = "CUDAExecutionProvider",
        device_id: int = 0,
        batch_size: Union[int, str] = 1,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        system_prompt: str = "You are a helpful assistant.",
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        **kwargs,
    ) -> None:
        super().__init__()

        self._model_dir = Path(model_dir)
        self._temperature = float(temperature)
        self._max_new_tokens = int(max_new_tokens)
        self._top_k = int(top_k)
        self._top_p = float(top_p)
        self._system_prompt = system_prompt
        self._min_pixels = int(min_pixels) if min_pixels is not None else None
        self._max_pixels = int(max_pixels) if max_pixels is not None else None
        self.batch_size_per_gpu = int(batch_size)
        self._rank = 0
        self._world_size = 1

        # Load ONNX sessions (vision + embedding + decoder)
        logger.info(f"OnnxVLMModel: loading from {self._model_dir}")
        self._sessions = OnnxModelSessions(
            str(self._model_dir),
            execution_provider=execution_provider,
            device_id=device_id,
        )

        # Load tokenizer from model_dir
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(str(self._model_dir))

        # Select and instantiate the appropriate image processor for this architecture.
        # The vision encoder's max-patch limit is passed so the processor can
        # automatically clamp max_pixels to a safe value.
        self._image_processor = _select_processor(
            self._model_dir,
            min_pixels=self._min_pixels,
            max_pixels=self._max_pixels,
            max_vision_patches=self._sessions.max_vision_patches,
        )

        # Read special token IDs
        gc = self._sessions.genai_config
        model_cfg = gc.get("model", {})

        # Image placeholder token ID — try genai_config first, then tokenizer
        self._image_token_id: int = self._resolve_image_token_id(model_cfg)

        # EOS token IDs
        raw_eos = model_cfg.get("eos_token_id", self._tokenizer.eos_token_id)
        if isinstance(raw_eos, int):
            raw_eos = [raw_eos]
        self._eos_token_ids: List[int] = list(raw_eos)

        # Spatial merge size for mrope computation
        self._spatial_merge_size: int = (
            model_cfg.get("vision", {}).get("spatial_merge_size", 2)
        )

        logger.info(
            f"OnnxVLMModel ready — image_token_id={self._image_token_id}, "
            f"eos={self._eos_token_ids}, spatial_merge_size={self._spatial_merge_size}, "
            f"processor={type(self._image_processor).__name__}, "
            f"max_vision_patches={self._sessions.max_vision_patches}"
        )

    # ------------------------------------------------------------------
    # lmms interface properties
    # ------------------------------------------------------------------

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def batch_size(self) -> int:
        return self.batch_size_per_gpu

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def max_length(self) -> int:
        return int(
            self._sessions.genai_config.get("model", {}).get("context_length", 2048)
        )

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def generate_until(self, requests: List[Instance]) -> List[str]:
        """Run ONNX inference for a list of generate_until requests.

        Each request carries a ``ChatMessages``-compatible payload.  The method
        processes requests one at a time (batch_size=1).
        """
        results: List[str] = []
        total_tokens = 0
        total_elapsed = 0.0
        exact_match_count = 0

        def _collate(x):
            return x[0], x[0]

        re_ords = utils.Collator(
            [req.args for req in requests],
            _collate,
            group_fn=lambda x: x[2],
            grouping=True,
        )
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="ONNX Inference")

        for chunk in chunks:
            # Chat model 6-tuple: ctx, doc_to_messages, gen_kwargs, doc_id, task, split
            ctx, doc_to_messages, all_gen_kwargs, doc_id, task, split = zip(*chunk)
            gen_kwargs = dict(all_gen_kwargs[0])

            for idx, (ids, task_name, split_name) in enumerate(
                zip(doc_id, task, split)
            ):
                doc = self.task_dict[task_name][split_name][ids]
                raw_messages = doc_to_messages[idx](doc)

                # Do not prepend system prompt here; it will be added in _infer_one with the exact format
                chat_messages = ChatMessages(messages=raw_messages)

                t0 = time.perf_counter()
                answer = self._infer_one(chat_messages, gen_kwargs)
                elapsed = time.perf_counter() - t0

                # Task documents use different keys for the ground truth (usually 'answer', 'target', or 'label')
                raw_target = str(doc.get("answer", doc.get("target", doc.get("label", ""))))
                
                if raw_target:
                    # Normalize both strings for a basic exact-match comparison
                    clean_target = raw_target.strip().lower()
                    clean_answer = answer.strip().lower()
                    
                    # --- NEW: Hugging Face Style Regex Extraction ---
                    # Check for exact word boundaries to ignore punctuation (e.g. "Yes.")
                    if re.search(rf'\b{re.escape(clean_target)}\b', clean_answer):
                        exact_match_count += 1
                    # Fallback for MME Yes/No pairs specifically
                    elif clean_target == "yes" and "yes" in clean_answer and "no" not in clean_answer:
                        exact_match_count += 1
                    elif clean_target == "no" and "no" in clean_answer and "yes" not in clean_answer:
                        exact_match_count += 1 

                # Count output tokens (approximate via tokenizer)
                n_tokens = len(self._tokenizer.encode(answer)) if answer else 0
                total_tokens += n_tokens
                total_elapsed += elapsed

                results.append(answer)
                self.cache_hook.add_partial(
                    "generate_until", (ctx[idx], gen_kwargs), answer
                )
                pbar.update(1)

        pbar.close()

        # --- NEW: Log the final match count ---
        logger.info(f"Debug: Exact matches during this generation run: {exact_match_count} / {len(requests)}")

        # Log throughput so lmms_eval writes a `throughput` section in results.json
        avg_speed = total_tokens / total_elapsed if total_elapsed > 0 else 0.0
        log_metrics(
            total_gen_tokens=total_tokens,
            total_elapsed_time=total_elapsed,
            avg_speed=avg_speed,
            additional_metrics={"rank": self.rank},
        )

        return re_ords.get_original(results)

    def _infer_one(self, chat_messages: ChatMessages, gen_kwargs: dict) -> str:
        """Run inference for a single ChatMessages instance.

        Parameters
        ----------
        chat_messages : ChatMessages
        gen_kwargs : dict
            May contain ``max_new_tokens``, ``temperature``, ``top_p``, ``top_k``.

        Returns
        -------
        str
            Decoded model response.
        """
        # Extract image URLs (file paths) from the message
        image_urls, _videos, _audios = chat_messages.extract_media()

        # Load PIL images from file paths / URLs
        pil_images: List[Image.Image] = []
        for url in image_urls:
            if isinstance(url, Image.Image):
                pil_images.append(url.convert("RGB"))
            elif isinstance(url, str):
                try:
                    pil_images.append(Image.open(url).convert("RGB"))
                except Exception as exc:
                    logger.warning(f"Could not open image '{url}': {exc}")
            else:
                logger.warning(f"Unexpected image type {type(url)}, skipping")

        # 1. Vision Preprocessing & Encoding (MUST BE PRESERVED)
        # ====================================================================
        image_features: Optional[np.ndarray] = None
        image_grid_thw: Optional[np.ndarray] = None

        if pil_images and self._sessions.vision_session is not None:
            # The ONNX vision encoder was exported for a single image at a time.
            # Multi-image questions (e.g. MMMU) must be processed one image at a
            # time; the features are concatenated before being merged into embeddings.
            fdt = self._sessions.float_dtype
            vision_input_names = [inp.name for inp in self._sessions.vision_session.get_inputs()]
            ort_to_np = {"tensor(int32)": np.int32, "tensor(int64)": np.int64}
            thw_dtype = np.int32
            for inp in self._sessions.vision_session.get_inputs():
                if inp.name == "image_grid_thw":
                    thw_dtype = ort_to_np.get(inp.type, np.int32)
                    break

            all_features = []
            all_thw = []
            for pil_img in pil_images:
                proc_out = self._image_processor([pil_img])
                pv_single: np.ndarray = proc_out["pixel_values"].astype(fdt)
                thw_single = proc_out["image_grid_thw"]  # [1, 3]
                vision_inputs = {"pixel_values": pv_single}
                if "image_grid_thw" in vision_input_names:
                    vision_inputs["image_grid_thw"] = thw_single.astype(thw_dtype)
                feats = self._sessions.vision_session.run(None, vision_inputs)[0]
                all_features.append(feats)
                all_thw.append(thw_single[0])  # [3]

            image_features = np.concatenate(all_features, axis=0)
            image_grid_thw = np.stack(all_thw, axis=0)  # [num_images, 3]
            logger.debug(f"Vision encoder output: {image_features.shape}, image_grid_thw={image_grid_thw}")

        # ====================================================================
        # 2. HF-Aligned Prompt Builder & Tokenization
        # ====================================================================
        # The chat template (chat_template.jinja lines 22-34) only outputs a
        # system block when messages[0].role == 'system' — there is no default.
        # Without it the model has no instruction context and ignores the task.
        # lmms-eval's _build_user_turn never adds a system message, so we add it
        # here, matching what qwen3_vl_chat.py does.
        #
        # Also: lmms-eval builds ChatMessage.content as List[ChatContent] (Pydantic
        # objects). Passing them directly to apply_chat_template fails silently —
        # the tokenizer's preprocessing uses isinstance(item, dict) / .get() checks
        # that skip Pydantic objects, dropping the question text. Convert to plain dicts.
        hf_messages: list = []
        if not any(msg.role == "system" for msg in chat_messages.messages):
            hf_messages.append({
                "role": "system",
                "content": [{"type": "text", "text": self._system_prompt}],
            })

        for msg in chat_messages.messages:
            plain_content = []
            for item in msg.content:
                if item.type == "text":
                    plain_content.append({"type": "text", "text": item.text})
                elif item.type == "image":
                    # Simple marker — no URL; actual patches come from the
                    # vision encoder and are merged via merge_visual_embeddings.
                    plain_content.append({"type": "image"})
            hf_messages.append({"role": msg.role, "content": plain_content})

        # Fallback: if images were provided but none appear in the messages,
        # prepend the placeholder to the first user turn.
        if pil_images:
            has_img = any(
                any(c.get("type") == "image" for c in m["content"])
                for m in hf_messages
            )
            if not has_img:
                for m in hf_messages:
                    if m["role"] == "user":
                        m["content"].insert(0, {"type": "image"})
                        break

        logger.debug(f"hf_messages roles: {[m['role'] for m in hf_messages]}, "
                     f"content types: {[[c['type'] for c in m['content']] for m in hf_messages]}")

        encoded = self._tokenizer.apply_chat_template(
            hf_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )

        if hasattr(encoded, "input_ids"):
            encoded = encoded.input_ids
        elif hasattr(encoded, "keys") and "input_ids" in encoded:
            encoded = encoded["input_ids"]

        input_ids = np.array(encoded, dtype=np.int64)
        if input_ids.ndim == 1:
            input_ids = np.expand_dims(input_ids, axis=0)

        logger.debug(f"Decoded prompt (sans image tokens): "
                     f"{self._tokenizer.decode([t for t in input_ids[0] if t != self._image_token_id])}")

        # ====================================================================
        # 3. Text Embedding & Feature Merging
        # ====================================================================
        inputs_embeds: np.ndarray = self._sessions.embedding_session.run(
            None, {"input_ids": input_ids}
        )[0]

        if image_features is not None:
            inputs_embeds, input_ids = merge_visual_embeddings(
                input_ids,
                inputs_embeds,
                image_features,
                self._image_token_id,
            )

        # Build attention mask and M-RoPE position IDs
        seq_len = inputs_embeds.shape[1]
        attention_mask = np.ones((1, seq_len), dtype=np.int64)
        

        if self._sessions.position_ids_shape != "none":
            position_ids = compute_mrope_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                image_token_id=self._image_token_id,
                spatial_merge_size=self._spatial_merge_size,
                position_ids_shape=self._sessions.position_ids_shape,
            )
        else:
            # Fallback: simple sequential position IDs [1, seq_len]
            position_ids = np.arange(seq_len, dtype=np.int64).reshape(1, -1)

        # For M-RoPE with images, after-image text positions are offset by
        # max(H_grid, W_grid) to avoid colliding with image grid coordinates,
        # so the last prefill text position < seq_len - 1. The decode loop must
        # continue from that last position, not from past_len (KV cache size).
        initial_decode_pos: Optional[int] = None
        if (
            self._sessions.position_ids_shape in ("batch_first_3d", "sections_first_3d")
            and image_grid_thw is not None
        ):
            initial_decode_pos = int(position_ids[0, 0, -1]) + 1

        # Override generation params from task gen_kwargs
        max_new_tokens = int(gen_kwargs.get("max_new_tokens", self._max_new_tokens))
        temperature = float(gen_kwargs.get("temperature", self._temperature))
        top_p = float(gen_kwargs.get("top_p", self._top_p) or self._top_p)
        top_k = int(gen_kwargs.get("top_k", self._top_k) or self._top_k)
        if temperature <= 0.0:
            temperature = 0.0

        until = gen_kwargs.get("until", [self._tokenizer.eos_token])
        if isinstance(until, str):
            until = [until]
        if not isinstance(until, list):
            until = [self._tokenizer.eos_token]
        until = [u for u in until if u]

        generated_ids = greedy_generate(
            sessions=self._sessions,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            eos_token_ids=self._eos_token_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_strings=until,
            tokenizer=self._tokenizer,
            initial_decode_pos=initial_decode_pos,
        )

        answer = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        for term in until:
            if term and term in answer:
                answer = answer.split(term)[0]
        return answer.strip()

    # ------------------------------------------------------------------
    # Required lmms abstract methods
    # ------------------------------------------------------------------

    def loglikelihood(
        self, requests: List[Instance]
    ) -> List[Tuple[float, bool]]:
        raise NotImplementedError(
            "OnnxVLMModel does not support loglikelihood. "
            "Use generate_until tasks only."
        )

    def generate_until_multi_round(
        self, requests: List[Instance]
    ) -> List[str]:
        raise NotImplementedError(
            "OnnxVLMModel does not support multi-round generation."
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve_image_token_id(self, model_cfg: dict) -> int:
        """Determine the image placeholder token ID.

        Priority:
        1. ``genai_config.json`` → ``model.image_token_id``
        2. Tokenizer vocab lookup for known Qwen-VL image tokens
        3. Hard-coded fallback (151655 = ``<|image_pad|>`` for Qwen3-VL)
        """
        # From genai_config
        if "image_token_id" in model_cfg:
            return int(model_cfg["image_token_id"])

        # From tokenizer vocab
        for candidate in ["<|image_pad|>", "<|vision_pad|>", "<image>", "<img>"]:
            tid = self._tokenizer.convert_tokens_to_ids(candidate)
            if tid is not None and tid != self._tokenizer.unk_token_id:
                logger.info(f"Image token: '{candidate}' → ID {tid}")
                return int(tid)

        logger.warning(
            "Could not determine image_token_id; defaulting to 151655 (<|image_pad|>)"
        )
        return 151655


