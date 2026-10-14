"""
ONNX Runtime backend for lm-evaluation-harness.

Supports loglikelihood-based tasks (MMLU, ARC, HellaSwag, WinoGrande, BoolQ, etc.)
using a standard HuggingFace-exported ONNX model and onnxruntime for inference.

No KV-cache is required — each (context, continuation) pair is scored with a
single forward pass, which is exactly what loglikelihood tasks need.

Usage
-----
    from ti_llm_benchmark.backends.onnx_lm import OnnxLM
    import lm_eval

    lm = OnnxLM(
        pretrained="path/to/model.onnx",
        tokenizer="meta-llama/Llama-3.2-1B",
        batch_size=4,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    results = lm_eval.simple_evaluate(model=lm, tasks=["mmlu"], num_fewshot=5)

Expected ONNX model I/O
-----------------------
    Inputs:
        input_ids      : int64[batch, seq_len]
        attention_mask : int64[batch, seq_len]   (optional but recommended)
    Outputs:
        logits         : float32[batch, seq_len, vocab_size]
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from pathlib import Path

from lm_eval.api.model import TemplateLM
from lm_eval.models.utils import Collator, chunks

from ti_llm_benchmark.backends.onnx_session import (
    _load_genai_config,
    _log_softmax,
    _resolve_providers,
)

if TYPE_CHECKING:
    from lm_eval.api.instance import Instance

eval_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# OnnxLM
# ---------------------------------------------------------------------------

class OnnxLM(TemplateLM):
    """ONNX Runtime backend for lm-evaluation-harness loglikelihood tasks.

    Subclasses :class:`lm_eval.api.model.TemplateLM` which provides:
    - ``loglikelihood()``  — tokenises pairs and calls ``_loglikelihood_tokens``
    - ``_encode_pair()``   — handles context/continuation tokenisation split

    This class only needs to implement:
    - ``_loglikelihood_tokens()``  — the actual ORT forward pass + scoring
    - ``loglikelihood_rolling()``  — chunked perplexity
    - ``generate_until()``         — stub (not needed for MMLU)
    - ``eot_token_id`` property
    - ``tok_encode()`` / ``tok_decode()``

    Tokenizer auto-detection
    ------------------------
    When ``tokenizer`` is ``None`` (the default), the class looks for a
    HuggingFace tokenizer in the same directory as the ``.onnx`` file.
    This covers the common case where the model directory contains both
    ``model.onnx`` and the tokenizer files (``tokenizer.json``,
    ``tokenizer_config.json``, ``special_tokens_map.json``, etc.).
    """

    _DEFAULT_MAX_LENGTH: int = 2048

    def __init__(
        self,
        pretrained: str,
        tokenizer: str | None = None,
        max_length: int | None = None,
        max_gen_toks: int = 256,
        batch_size: int = 16,
        max_batch_size: int | None = None,
        device: str | None = "cuda",
        providers: list[str] | None = None,
        provider_options: list[dict] | None = None,
        sess_options: Any | None = None,
        add_bos_token: bool | None = None,
        **kwargs,
    ) -> None:
        """Initialise the ONNX Runtime backend.

        Args:
            pretrained: Path to the ``.onnx`` model file.
            tokenizer: HuggingFace tokenizer identifier (Hub ID or local path).
                If ``None`` (default), the tokenizer is loaded from the same
                directory as the ``.onnx`` file.  This works when the model
                directory contains ``tokenizer.json`` / ``tokenizer_config.json``
                alongside the ONNX weights.
            max_length: Maximum sequence length in tokens.  Defaults to 2048.
            batch_size: Number of (context, continuation) pairs to score per
                ORT forward pass.  Defaults to 16, which gives good GPU
                utilisation for most models without exceeding typical GPU memory.
                Reduce if you encounter OOM errors.
            max_batch_size: Ignored (kept for API compatibility with harness).
            device: Execution device shorthand.  Ignored when ``providers`` is
                set explicitly.  Accepted values:

                * ``"auto"`` (default) — use CUDA if available, else CPU.
                * ``"cuda"`` / ``"gpu"`` — force ``CUDAExecutionProvider``.
                * ``"cpu"`` — force ``CPUExecutionProvider``.
                * ``"cuda:N"`` — CUDA device N (sets ``device_id`` in provider
                  options).

            providers: Full ORT execution-provider list in priority order, e.g.
                ``["CUDAExecutionProvider", "CPUExecutionProvider"]``.
                When set, ``device`` is ignored.
            provider_options: Per-provider option dicts, parallel to
                ``providers``.  E.g. ``[{"device_id": 1}, {}]`` to use GPU 1.
                When ``None``, sensible defaults are applied automatically.
            sess_options: Optional ``onnxruntime.SessionOptions`` object for
                fine-grained ORT configuration (thread counts, graph opts, etc.).
                When ``None`` (default), optimised defaults are applied
                automatically (all graph optimisations enabled, memory pattern
                and memory reuse enabled, sequential execution mode).
            add_bos_token: Whether to prepend the BOS token to every input.
                ``None`` (default) reads the tokeniser's ``add_bos_token``
                attribute and falls back to ``False``.
            **kwargs: Silently absorbed for forward-compatibility.
        """
        super().__init__()

        # ------------------------------------------------------------------ #
        # 1. Import onnxruntime (deferred so the package is optional)
        # ------------------------------------------------------------------ #
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for OnnxLM. "
                "Install it with:  pip install onnxruntime  "
                "(or onnxruntime-gpu for CUDA support)"
            ) from exc

        # ------------------------------------------------------------------ #
        # 2. Load tokeniser
        # ------------------------------------------------------------------ #
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "transformers is required for OnnxLM tokenisation. "
                "Install it with:  pip install transformers"
            ) from exc

        # Auto-detect tokenizer from the model directory when not specified.
        # This handles the common packaging pattern where tokenizer files
        # (tokenizer.json, tokenizer_config.json, special_tokens_map.json,
        # vocab.json / merges.txt, etc.) live alongside the .onnx file.
        #
        # Support two calling conventions:
        #   1. --model path/to/model.onnx  → tokenizer files are in the same dir
        #   2. --model path/to/fp16/       → pretrained IS the model dir itself
        _pretrained_path = Path(pretrained)
        if _pretrained_path.is_dir():
            model_dir = str(_pretrained_path)
        else:
            model_dir = str(_pretrained_path.parent)
        if tokenizer is None:
            eval_logger.info(
                f"No tokenizer specified — auto-detecting from model "
                f"directory: {model_dir}"
            )
            tokenizer = model_dir

        eval_logger.info(f"Loading tokenizer: {tokenizer}")
        try:
            # use_fast=True forces transformers to load from tokenizer.json
            # (the HuggingFace tokenizers-library fast tokenizer) rather than
            # trying to instantiate the slow tokenizer class named in
            # tokenizer_config.json.  This is important for onnxruntime-genai
            # exports where tokenizer_config.json specifies a slow class (e.g.
            # "Qwen2Tokenizer") but the directory only ships tokenizer.json —
            # the slow class requires tiktoken/sentencepiece which may not be
            # installed, even though the fast tokenizer works fine without them.
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer, use_fast=True)
        except ValueError as exc:
            msg = str(exc)
            if "sentencepiece" in msg or "tiktoken" in msg or "slow tokenizer" in msg:
                raise ValueError(
                    f"{msg}\n\n"
                    "The tokenizer for this model requires additional packages.\n"
                    "Install them with:\n"
                    "    pip install sentencepiece tiktoken\n"
                    "Then re-run the evaluation."
                ) from exc
            raise

        # ------------------------------------------------------------------ #
        # Read genai_config.json for authoritative token IDs.
        #
        # Models exported with onnxruntime-genai ship a genai_config.json
        # alongside the .onnx file.  This file contains the correct
        # bos_token_id / eos_token_id for the model, which may differ from
        # what the bundled tokenizer_config.json reports (especially when
        # tokenizer_class is a non-standard backend like "TokenizersBackend").
        # ------------------------------------------------------------------ #
        _genai_cfg = _load_genai_config(model_dir)
        _model_cfg: dict[str, Any] = _genai_cfg.get("model", {})

        # bos_token_id from genai_config (e.g. 128000 for Llama-3.2)
        _genai_bos_id: int | None = _model_cfg.get("bos_token_id")

        # eos_token_id may be an int or a list (Llama-3.2 has [128001, 128008, 128009])
        _genai_eos_raw = _model_cfg.get("eos_token_id")
        if isinstance(_genai_eos_raw, list):
            _genai_eos_id: int | None = _genai_eos_raw[0] if _genai_eos_raw else None
        elif isinstance(_genai_eos_raw, int):
            _genai_eos_id = _genai_eos_raw
        else:
            _genai_eos_id = None

        # Store BOS token ID for use in prefix_token_id override (Fix 2).
        self._bos_token_id: int | None = _genai_bos_id

        if _genai_bos_id is not None:
            eval_logger.info(
                f"genai_config.json: bos_token_id={_genai_bos_id}, "
                f"eos_token_id={_genai_eos_raw}"
            )

        # ------------------------------------------------------------------ #
        # Determine BOS-token behaviour (Fix 1).
        #
        # Priority:
        #   1. Explicit add_bos_token argument → use as-is.
        #   2. genai_config.json has a bos_token_id → set add_bos_token=True.
        #      (The model was exported expecting BOS to be prepended.)
        #   3. Tokenizer attribute add_bos_token → use it.
        #   4. Fall back to False (safe default for models without BOS).
        #
        # The old code only used path 3/4, which returned False for Llama-3.2
        # because the bundled tokenizer_config.json uses "TokenizersBackend"
        # and does not expose add_bos_token=True as a Python attribute.
        # ------------------------------------------------------------------ #
        if add_bos_token is not None:
            # Explicit override always wins.
            self.add_bos_token: bool = add_bos_token
        elif _genai_bos_id is not None:
            # genai_config.json is present and has a BOS token → prepend it.
            self.add_bos_token = True
            eval_logger.info(
                f"add_bos_token set to True based on genai_config.json "
                f"bos_token_id={_genai_bos_id}"
            )
        else:
            # Fall back to the tokenizer's own attribute (may be False for
            # non-standard tokenizer configs).
            self.add_bos_token = bool(
                getattr(self.tokenizer, "add_bos_token", False)
            )

        # Ensure pad token exists (needed for batch padding)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            eval_logger.warning(
                "Tokenizer has no pad_token_id; using eos_token_id "
                f"({self.tokenizer.eos_token_id}) as pad token."
            )

        # ------------------------------------------------------------------ #
        # 3. Resolve execution providers
        # ------------------------------------------------------------------ #
        if providers is None:
            providers, provider_options = _resolve_providers(ort, device)
        elif provider_options is None:
            provider_options = [{}] * len(providers)

        eval_logger.info(
            f"Loading ONNX model: {pretrained}  |  providers: {providers}"
        )

        # ------------------------------------------------------------------ #
        # 4. Create ORT InferenceSession
        #
        # Opt 3: When no sess_options are provided, apply performance-oriented
        # defaults:
        #   - ORT_ENABLE_ALL: enables constant folding, node fusion (e.g.
        #     LayerNorm, Attention), and other graph-level optimisations.
        #   - enable_mem_pattern / enable_mem_reuse: allow ORT to reuse
        #     pre-allocated memory buffers across runs, reducing allocation
        #     overhead on repeated forward passes.
        #   - ORT_SEQUENTIAL: single-GPU inference is faster with sequential
        #     execution than with the parallel executor.
        # ------------------------------------------------------------------ #
        if sess_options is None:
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )
            sess_options.enable_mem_pattern = True
            sess_options.enable_mem_reuse = True
            sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            eval_logger.info(
                "ORT SessionOptions: graph_optimization=ORT_ENABLE_ALL, "
                "mem_pattern=True, mem_reuse=True, execution=SEQUENTIAL"
            )

        self.session = ort.InferenceSession(
            pretrained,
            sess_options=sess_options,
            providers=providers,
            provider_options=provider_options,
        )

        # Introspect I/O names
        self._input_names: list[str] = [
            inp.name for inp in self.session.get_inputs()
        ]
        self._output_names: list[str] = [
            out.name for out in self.session.get_outputs()
        ]
        eval_logger.info(
            f"ORT session inputs : {self._input_names}"
        )
        eval_logger.info(
            f"ORT session outputs: {self._output_names}"
        )

        # ------------------------------------------------------------------ #
        # 4a. Introspect required inputs — single pass over I/O metadata.
        #
        # Read every flag from the actual model I/O so that both the standard
        # HF-ONNX format and the EdgeLLM format are handled data-driven:
        #
        #   Standard HF ONNX:
        #     input_ids [batch, seq]  attention_mask  position_ids (optional)
        #     logits [batch, seq, vocab]
        #
        #   EdgeLLM (nvfp4 / TRT-optimised):
        #     inputs_embeds [batch, seq, hidden]   last_token_ids [batch, 1]
        #     seqlens_k [batch]   total_sequence_length []
        #     rope_cos_cache / rope_sin_cache [max_pos, head_dim/2]
        #     logits [batch, 1, vocab]   (single gathered position)
        # ------------------------------------------------------------------ #
        _in_set: set[str] = set(self._input_names)

        # Primary input type
        self._is_edgellm: bool         = "inputs_embeds"          in _in_set
        # Optional standard inputs
        self._has_attention_mask: bool = "attention_mask"          in _in_set
        self._has_position_ids: bool   = "position_ids"            in _in_set
        # EdgeLLM-specific inputs
        self._needs_seqlens_k: bool    = "seqlens_k"               in _in_set
        self._needs_last_token_ids: bool = "last_token_ids"        in _in_set
        self._needs_rope_cache: bool   = "rope_cos_cache"          in _in_set

        # KV-cache: past inputs and present outputs
        _input_meta_by_name = {
            inp.name: inp for inp in self.session.get_inputs()
        }
        self._kv_input_meta: list[tuple[str, tuple]] = [
            (inp.name, tuple(inp.shape))
            for inp in self.session.get_inputs()
            if inp.name.startswith("past_key_values")
        ]
        self._present_output_names: list[str] = [
            name for name in self._output_names if name.startswith("present.")
        ]
        # Map present.N.key/value → past_key_values.N.key/value for KV hand-off
        self._present_to_past_map: dict[str, str] = {
            name: name.replace("present.", "past_key_values.", 1)
            for name in self._present_output_names
            if name.replace("present.", "past_key_values.", 1) in _in_set
        }

        # ------------------------------------------------------------------ #
        # 4b. Validate and log detected format.
        # ------------------------------------------------------------------ #
        if not self._is_edgellm and "input_ids" not in _in_set:
            eval_logger.warning(
                "Neither 'input_ids' nor 'inputs_embeds' found in ORT model inputs. "
                f"Available: {self._input_names}. Inference may fail."
            )

        if "logits" not in self._output_names:
            eval_logger.warning(
                "'logits' not found in ORT outputs. Will use first output as logits. "
                f"Available: {self._output_names}."
            )
            self._logits_output_name: str = self._output_names[0]
        else:
            self._logits_output_name = "logits"

        if self._kv_input_meta:
            eval_logger.info(
                f"Detected {len(self._kv_input_meta)} KV-cache inputs "
                f"and {len(self._present_output_names)} present outputs."
            )

        _fmt = "EdgeLLM (inputs_embeds)" if self._is_edgellm else "Standard (input_ids)"
        eval_logger.info(
            f"Model format: {_fmt} | "
            f"attention_mask={self._has_attention_mask} "
            f"position_ids={self._has_position_ids} "
            f"seqlens_k={self._needs_seqlens_k} "
            f"rope_cache={self._needs_rope_cache}"
        )

        # ------------------------------------------------------------------ #
        # 4c. Dtype detection.
        # ------------------------------------------------------------------ #
        try:
            import ml_dtypes
            _bf16_dtype: np.dtype = ml_dtypes.bfloat16
        except ImportError:
            _bf16_dtype = np.dtype("float32")
            eval_logger.warning(
                "ml_dtypes not found; bfloat16 model inputs will be sent as "
                "float32.  Install ml_dtypes for native bfloat16 support: "
                "pip install ml_dtypes"
            )

        _ORT_DTYPE_MAP: dict[str, np.dtype] = {
            "tensor(float)":    np.dtype("float32"),
            "tensor(float16)":  np.dtype("float16"),
            "tensor(double)":   np.dtype("float64"),
            "tensor(int32)":    np.dtype("int32"),
            "tensor(int64)":    np.dtype("int64"),
            "tensor(bfloat16)": _bf16_dtype,
        }

        # input_ids dtype (standard models; bf16 path uses uint16 reinterpretation)
        _input_ids_node = _input_meta_by_name.get("input_ids")
        _input_ids_ort_type: str = getattr(_input_ids_node, "type", "tensor(int64)")
        if _input_ids_ort_type == "tensor(bfloat16)":
            self._input_ids_dtype: np.dtype = np.dtype("uint16")
            eval_logger.info(
                "input_ids ORT type is bfloat16; will cast token IDs to uint16 "
                "(raw-byte reinterpretation for ORT bf16 feed path)"
            )
        else:
            self._input_ids_dtype = np.dtype("int64")

        # KV-cache dtype (float16 for EdgeLLM, float32 for most standard models)
        self._kv_dtype: np.dtype = np.dtype("float32")
        if self._kv_input_meta:
            first_kv_node = _input_meta_by_name.get(self._kv_input_meta[0][0])
            if first_kv_node is not None:
                self._kv_dtype = _ORT_DTYPE_MAP.get(
                    first_kv_node.type, np.dtype("float32")
                )

        # ------------------------------------------------------------------ #
        # 4d. EdgeLLM resource loading (embedding table + RoPE cache).
        # ------------------------------------------------------------------ #
        self._embed_weight: np.ndarray | None = None
        self._rope_cos: np.ndarray | None = None
        self._rope_sin: np.ndarray | None = None

        if self._is_edgellm:
            embed_path = Path(model_dir) / "embedding.safetensors"
            if not embed_path.is_file():
                raise RuntimeError(
                    f"EdgeLLM format requires 'embedding.safetensors' alongside the "
                    f".onnx file but it was not found in {model_dir}."
                )
            try:
                from safetensors.numpy import load_file as _st_load
            except ImportError as exc:
                raise ImportError(
                    "safetensors is required for EdgeLLM models. "
                    "Install with: pip install safetensors"
                ) from exc
            _st_weights = _st_load(str(embed_path))
            _raw_embed = next(iter(_st_weights.values()))
            self._embed_weight = _raw_embed.astype(np.float16)
            eval_logger.info(
                f"EdgeLLM: loaded {embed_path.name}  "
                f"shape={self._embed_weight.shape}  dtype={self._embed_weight.dtype}"
            )

            if self._needs_rope_cache:
                self._rope_cos, self._rope_sin = self._build_rope_cache_tables(model_dir)
                eval_logger.info(
                    f"EdgeLLM: RoPE cache built  "
                    f"cos={self._rope_cos.shape}  sin={self._rope_sin.shape}"
                )

            # ---------------------------------------------------------------- #
            # IOBinding setup for EdgeLLM CUDA inference.
            #
            # FP8-block-quantised models (FLOAT8E4M3FN with block_size in
            # DequantizeLinear) require that all tensors stay on CUDA — the CPU
            # provider has no kernel for that op combination.  Using
            # session.run() with numpy arrays causes ORT to route the node to
            # CPU (fallback) which then fails.  IOBinding keeps every buffer on
            # the GPU so ORT dispatches the FP8 DequantizeLinear to the CUDA
            # kernel that does support it (mirrors trt_to_ort_inference_test.py).
            # ---------------------------------------------------------------- #
            self._use_iobinding: bool = False
            self._embed_tensor  = None   # torch.Tensor on CUDA
            self._rope_cos_t    = None   # torch.Tensor on CUDA
            self._rope_sin_t    = None   # torch.Tensor on CUDA
            # vocab size and KV geometry (needed to pre-allocate output buffers)
            self._vocab_size: int = 0
            self._kv_num_heads: int = 8
            self._kv_head_dim: int  = 128
            self._num_kv_layers: int = len(self._kv_input_meta) // 2

            _cuda_active = any(
                "CUDA" in p for p in self.session.get_providers()
            )
            if _cuda_active:
                try:
                    import torch as _torch
                    _dev_id = 0
                    # Extract device id from provider options when available
                    _prov_opts = getattr(self.session, "_provider_options", None)
                    if _prov_opts:
                        for _po in _prov_opts:
                            if isinstance(_po, dict) and "device_id" in _po:
                                _dev_id = int(_po["device_id"])
                                break
                    self._torch_device = f"cuda:{_dev_id}"

                    # Move static tensors to CUDA once
                    self._embed_tensor = _torch.from_numpy(
                        self._embed_weight
                    ).to(self._torch_device)
                    if self._rope_cos is not None:
                        self._rope_cos_t = _torch.from_numpy(self._rope_cos).to(self._torch_device)
                        self._rope_sin_t = _torch.from_numpy(self._rope_sin).to(self._torch_device)

                    # Vocab size from logits output shape
                    _logits_meta = next(
                        o for o in self.session.get_outputs()
                        if o.name == self._logits_output_name
                    )
                    self._vocab_size = int(_logits_meta.shape[-1])

                    # KV geometry from first KV input
                    if self._kv_input_meta:
                        _, _kv_s = self._kv_input_meta[0]
                        self._kv_num_heads = int(_kv_s[1]) if isinstance(_kv_s[1], int) else 8
                        self._kv_head_dim  = int(_kv_s[3]) if isinstance(_kv_s[3], int) else 128

                    self._use_iobinding = True
                    eval_logger.info(
                        f"EdgeLLM: IOBinding enabled on {self._torch_device}  "
                        f"vocab={self._vocab_size}  "
                        f"kv_layers={self._num_kv_layers}×{self._kv_num_heads}h×{self._kv_head_dim}d"
                    )
                except Exception as _iob_exc:
                    eval_logger.warning(
                        f"EdgeLLM: IOBinding setup failed ({_iob_exc}). "
                        "Falling back to numpy session.run() — FP8 models may fail."
                    )

        # ------------------------------------------------------------------ #
        # 4e. Empty-KV-cache dict, keyed by batch size (reused across batches).
        # ------------------------------------------------------------------ #
        self._kv_cache_by_bsz: dict[int, dict[str, np.ndarray]] = {}

        # ------------------------------------------------------------------ #
        # 5. Store configuration
        # ------------------------------------------------------------------ #
        self.max_length: int = max_length or self._DEFAULT_MAX_LENGTH
        self.max_gen_toks: int = int(max_gen_toks)
        self.batch_size: int = int(batch_size)
        self.pretrained: str = pretrained

        eval_logger.info(
            f"OnnxLM ready | max_length={self.max_length} "
            f"max_gen_toks={self.max_gen_toks} "
            f"batch_size={self.batch_size} "
            f"add_bos_token={self.add_bos_token}"
        )

    # ---------------------------------------------------------------------- #
    # Required TemplateLM abstract properties / methods
    # ---------------------------------------------------------------------- #

    @property
    def eot_token_id(self) -> int:
        """End-of-text token ID used as the end-of-sequence marker."""
        return self.tokenizer.eos_token_id

    @property
    def prefix_token_id(self) -> int:
        """Token ID prepended to empty-context requests (i.e. the BOS token).

        ``TemplateLM`` uses this as the conditioning token when the context
        string is empty.  The default implementation returns ``eot_token_id``
        (i.e. EOS), which is wrong for models like Llama-3.2 where BOS
        (``<|begin_of_text|>``, ID 128000) and EOS/EOT are different tokens.

        Fix 2: When ``genai_config.json`` provides a ``bos_token_id`` we use
        that instead, ensuring empty-context requests are conditioned on the
        correct BOS token rather than the EOS/EOT token.
        """
        if self._bos_token_id is not None:
            return self._bos_token_id
        # Fall back to the tokenizer's bos_token_id if available, then eot.
        tok_bos = getattr(self.tokenizer, "bos_token_id", None)
        if tok_bos is not None:
            return tok_bos
        return self.eot_token_id

    @property
    def tokenizer_name(self) -> str:
        """Tokenizer name used to fingerprint request caches."""
        return self.tokenizer.name_or_path

    def tok_encode(
        self,
        string: str,
        add_special_tokens: bool | None = None,
        left_truncate_len: int | None = None,
        **kwargs,
    ) -> list[int]:
        """Encode a string to a list of token IDs.

        Args:
            string: Text to tokenise.
            add_special_tokens: Override special-token behaviour.
                ``None`` uses the tokeniser default (respecting
                ``self.add_bos_token``).
            left_truncate_len: If set, keep only the last N tokens.

        Returns:
            List of integer token IDs.
        """
        if add_special_tokens is None:
            # Respect the model's BOS preference
            special_kwargs: dict[str, Any] = (
                {"add_special_tokens": self.add_bos_token}
                if self.add_bos_token is not None
                else {}
            )
        else:
            special_kwargs = {"add_special_tokens": add_special_tokens}

        tokens: list[int] = self.tokenizer.encode(string, **special_kwargs)

        if left_truncate_len is not None:
            tokens = tokens[-left_truncate_len:]

        return tokens

    def tok_decode(
        self,
        tokens: list[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode a list of token IDs back to a string."""
        return self.tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)

    # ---------------------------------------------------------------------- #
    # KV-cache helper
    # ---------------------------------------------------------------------- #

    def _build_empty_kv_cache(self, batch_size: int) -> dict[str, np.ndarray]:
        """Return zero-length past_key_values tensors for a full-context pass.

        When the ONNX model was exported with KV-cache inputs, we must supply
        them even for a full-context (no-cache) forward pass.  We satisfy the
        requirement by providing tensors with ``past_seq_len = 0``.

        The shape template stored in ``self._kv_input_meta`` comes from the
        model's input metadata.  Symbolic dimensions (strings like ``'batch'``,
        ``'past_sequence_length'``, etc.) are resolved as follows:

        * Dimension 0 (batch)         → ``batch_size``
        * Dimension 2 (past_seq_len)  → ``0``   (empty cache)
        * All other dims              → taken as-is if int, else ``1`` as fallback

        Opt 2: Results are cached in ``self._kv_cache_by_bsz`` keyed by
        ``batch_size``.  Repeated calls with the same batch size return the
        cached dict directly, avoiding repeated ``np.zeros`` allocations.

        Args:
            batch_size: Number of sequences in the current batch.

        Returns:
            Dict mapping each KV input name to a zero-length array.
        """
        if batch_size in self._kv_cache_by_bsz:
            return self._kv_cache_by_bsz[batch_size]

        dtype = self._kv_dtype

        feed: dict[str, np.ndarray] = {}
        for name, shape_template in self._kv_input_meta:
            resolved: list[int] = []
            for dim_idx, dim in enumerate(shape_template):
                if isinstance(dim, int):
                    if dim_idx == 0:
                        resolved.append(batch_size)
                    elif dim_idx == 2:
                        resolved.append(0)          # past_seq_len = 0
                    else:
                        resolved.append(dim)
                else:
                    # Symbolic dim (string): use positional heuristic
                    if dim_idx == 0:
                        resolved.append(batch_size)
                    elif dim_idx == 2:
                        resolved.append(0)          # past_seq_len = 0
                    else:
                        resolved.append(1)          # safe fallback for head dims
            feed[name] = np.zeros(resolved, dtype=dtype)

        self._kv_cache_by_bsz[batch_size] = feed
        return feed

    # ---------------------------------------------------------------------- #
    # EdgeLLM helper methods
    # ---------------------------------------------------------------------- #

    def _build_rope_cache_tables(
        self, model_dir: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute RoPE cos/sin frequency tables from ``config.json``.

        Returns:
            ``(cos, sin)`` float16 arrays of shape ``[max_pos, head_dim // 2]``.
        """
        import json

        cfg_path = Path(model_dir) / "config.json"
        rope_theta = 10000.0
        max_pos    = 4096
        head_dim   = 128
        if cfg_path.is_file():
            with open(cfg_path) as fh:
                mcfg = json.load(fh)
            rope_theta = float(mcfg.get("rope_theta",              rope_theta))
            max_pos    = int(  mcfg.get("max_position_embeddings", max_pos))
            head_dim   = int(  mcfg.get("head_dim",                head_dim))
        inv_freq = 1.0 / (
            rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
        )
        freqs = np.outer(np.arange(max_pos, dtype=np.float64), inv_freq)
        return np.cos(freqs).astype(np.float16), np.sin(freqs).astype(np.float16)

    def _run_edgellm_step(
        self,
        input_ids: np.ndarray,
        past_kv: dict | None = None,
        past_len: int = 0,
    ) -> tuple[np.ndarray, dict]:
        """Run one EdgeLLM forward pass; return ``(logits_cpu, new_kv)``.

        Two paths depending on ``self._use_iobinding``:

        * **IOBinding** (CUDA torch tensors end-to-end): all buffers stay on
          the GPU so ORT dispatches FP8-block ``DequantizeLinear`` to its CUDA
          kernel.  Requires a compatible ``onnxruntime-gpu`` build and torch.
        * **session.run()** (numpy fallback): works with any ORT build that can
          execute the model operators (the path that was originally working).

        Args:
            input_ids: int64 numpy ``[batch, new_seq]``.
            past_kv:   KV-cache dict from the previous step, or ``None`` to
                       start fresh (empty past sequence).  Type must match the
                       active path: torch CUDA tensors for IOBinding, numpy
                       arrays for session.run().  For batch>1, KV-cache tensors
                       must already have the correct batch dimension.
            past_len:  Tokens already in the KV cache (0 for first prefill).

        Returns:
            ``(logits_cpu, new_kv)`` — float32 numpy ``[batch, vocab_size]``
            (squeezed to ``[vocab_size]`` when batch=1) and a fresh KV-cache
            dict for the next step.
        """
        batch_size = input_ids.shape[0]
        new_seq    = input_ids.shape[1]
        total_seq  = past_len + new_seq

        if self._use_iobinding:
            # ── IOBinding path (torch CUDA tensors) ─────────────────────────
            import torch

            if past_kv is None:
                empty = torch.empty(
                    (batch_size, self._kv_num_heads, 0, self._kv_head_dim),
                    dtype=torch.float16, device=self._torch_device,
                )
                past_kv = {
                    f"past_key_values.{i}.{t}": empty
                    for i in range(self._num_kv_layers) for t in ("key", "value")
                }

            ids_t  = torch.from_numpy(input_ids).to(self._torch_device)
            embeds = self._embed_tensor[ids_t]

            # last_token_ids: index of last real token per batch item
            last_ids_t = torch.full(
                (batch_size, 1), new_seq - 1, dtype=torch.int64, device=self._torch_device
            )
            seqlens_t  = torch.full(
                (batch_size,), total_seq - 1, dtype=torch.int32, device=self._torch_device
            )
            total_sl_t = torch.tensor(total_seq, dtype=torch.int32, device=self._torch_device)

            logits_out = torch.empty(
                (batch_size, 1, self._vocab_size), dtype=torch.float32, device=self._torch_device
            )
            pres_k = [
                torch.empty(
                    (batch_size, self._kv_num_heads, total_seq, self._kv_head_dim),
                    dtype=torch.float16, device=self._torch_device,
                )
                for _ in range(self._num_kv_layers)
            ]
            pres_v = [torch.empty_like(pres_k[0]) for _ in range(self._num_kv_layers)]

            io = self.session.io_binding()

            def _bi(name, t, dt): io.bind_input (name, "cuda", 0, dt, list(t.shape), t.data_ptr())
            def _bo(name, t, dt): io.bind_output(name, "cuda", 0, dt, list(t.shape), t.data_ptr())

            _bi("inputs_embeds",         embeds,     np.float16)
            _bi("last_token_ids",        last_ids_t, np.int64)
            _bi("seqlens_k",             seqlens_t,  np.int32)
            _bi("total_sequence_length", total_sl_t, np.int32)
            if self._rope_cos_t is not None:
                _bi("rope_cos_cache", self._rope_cos_t, np.float16)
                _bi("rope_sin_cache", self._rope_sin_t, np.float16)
            for k, v in past_kv.items():
                _bi(k, v, np.float16)

            _bo("logits", logits_out, np.float32)
            for i in range(self._num_kv_layers):
                _bo(f"present.{i}.key",   pres_k[i], np.float16)
                _bo(f"present.{i}.value", pres_v[i], np.float16)

            self.session.run_with_iobinding(io)

            # [batch, 1, vocab] → [batch, vocab]; squeeze if batch=1
            logits_cpu = logits_out[:, 0, :].cpu().numpy()
            if batch_size == 1:
                logits_cpu = logits_cpu[0]
            new_kv = {
                f"past_key_values.{i}.{t}": (pres_k[i] if t == "key" else pres_v[i])
                for i in range(self._num_kv_layers) for t in ("key", "value")
            }
            return logits_cpu, new_kv

        # ── session.run() path (numpy arrays) ───────────────────────────────
        if past_kv is None:
            past_kv = self._build_empty_kv_cache(batch_size)

        embeds = self._embed_weight[input_ids].astype(np.float16)

        feed: dict[str, np.ndarray] = {"inputs_embeds": embeds}
        if self._needs_last_token_ids:
            feed["last_token_ids"] = np.full((batch_size, 1), new_seq - 1, dtype=np.int64)
        if self._needs_seqlens_k:
            feed["seqlens_k"]             = np.full(batch_size, total_seq - 1, dtype=np.int32)
            feed["total_sequence_length"] = np.array(total_seq,       dtype=np.int32)
        if self._needs_rope_cache:
            feed["rope_cos_cache"] = self._rope_cos
            feed["rope_sin_cache"] = self._rope_sin
        feed.update(past_kv)

        outputs = self.session.run(None, feed)
        # outputs[0]: [batch, 1, vocab] → [batch, vocab]
        logits_cpu = outputs[0][:, 0, :].astype(np.float32)
        if batch_size == 1:
            logits_cpu = logits_cpu[0]
        new_kv = {
            self._present_to_past_map[name]: arr
            for name, arr in zip(self._output_names, outputs)
            if name in self._present_to_past_map
        }
        return logits_cpu, new_kv

    # ---------------------------------------------------------------------- #
    # Core scoring: _loglikelihood_tokens
    # ---------------------------------------------------------------------- #

    def _loglikelihood_tokens(
        self,
        requests: list[tuple[tuple[str, str], list[int], list[int]]],
        disable_tqdm: bool = False,
        override_bs: int | None = None,
    ) -> list[tuple[float, bool]]:
        """Score (context, continuation) token pairs using ORT.

        This is the single method that does all the heavy lifting for
        loglikelihood-based tasks (MMLU, ARC, HellaSwag, etc.).

        Args:
            requests: List of ``(request_str, context_enc, continuation_enc)``
                tuples where ``request_str`` is ``(context, continuation)``
                strings (used for caching), and ``*_enc`` are token ID lists.
            disable_tqdm: Suppress progress bar.
            override_bs: Override ``self.batch_size`` for this call.

        Returns:
            List of ``(logprob, is_greedy)`` tuples in the same order as
            ``requests``.
        """
        # Dispatch to the appropriate scoring path based on detected model format.
        if self._is_edgellm:
            return self._loglikelihood_tokens_edgellm(
                requests, disable_tqdm=disable_tqdm
            )

        from tqdm import tqdm

        res: list[tuple[float, bool]] = []

        # ------------------------------------------------------------------ #
        # Sort requests by total length (descending) to minimise padding.
        # Collator also handles restoring the original order at the end.
        # ------------------------------------------------------------------ #
        def _collate(req: tuple[tuple[str, str], list[int], list[int]]):
            toks = req[1] + req[2]
            return -len(toks), tuple(toks)

        re_ord = Collator(requests, sort_fn=_collate, group_by=None)

        batch_size = override_bs if override_bs is not None else self.batch_size

        pbar = tqdm(
            total=len(requests),
            disable=disable_tqdm,
            desc="OnnxLM loglikelihood",
        )

        for chunk in re_ord.get_batched(n=batch_size, batch_fn=None):
            # chunk: list of (request_str, context_enc, continuation_enc)

            # -------------------------------------------------------------- #
            # Build inp_tokens for each request in the chunk.
            # -------------------------------------------------------------- #
            inp_token_lists: list[list[int]] = []
            inplens: list[int] = []
            cont_toks_list: list[list[int]] = []

            for _, context_enc, continuation_enc in chunk:
                assert len(context_enc) > 0, "context_enc must not be empty"
                assert len(continuation_enc) > 0, "continuation_enc must not be empty"
                assert len(continuation_enc) <= self.max_length, (
                    f"continuation length {len(continuation_enc)} exceeds "
                    f"max_length {self.max_length}"
                )

                # Causal LM scoring:
                #   inp    = (ctx + cont)[-(max_length+1):][:-1]
                #   model predicts cont tokens from inp
                #
                #   CTX      CONT
                #   0 1 2 3 | 4 5 6 7 8 9   ← full sequence
                #   inp    0 1 2 3 | 4 5 6 7 8   ← last token dropped
                #   logits   1 2 3 | 4 5 6 7 8 9 ← we score positions 4..9
                inp_tokens = (context_enc + continuation_enc)[
                    -(self.max_length + 1) :
                ][:-1]

                inp_token_lists.append(inp_tokens)
                inplens.append(len(inp_tokens))
                cont_toks_list.append(continuation_enc)

            # -------------------------------------------------------------- #
            # Context deduplication (Opt 5).
            #
            # For multiple-choice tasks (MMLU, ARC, HellaSwag, WinoGrande),
            # all N answer choices for the same question share the same
            # context_enc.  The inp_tokens for each choice is:
            #
            #   inp_tokens = context_enc + continuation_enc[:-1]
            #
            # so the first len(context_enc) tokens are identical across all
            # choices.  We can run ONE forward pass per unique inp_tokens
            # prefix and reuse the logits for all continuations that share it.
            #
            # Strategy: group chunk items by tuple(inp_tokens) — items with
            # the same inp_tokens are identical forward passes.  Run each
            # unique inp_tokens once, cache the logits, then fan out to all
            # items that share it.
            #
            # Note: we key on inp_tokens (not context_enc) because inp_tokens
            # already encodes the truncation and the dropped last token, making
            # it the exact input to the model.  Two items with the same
            # inp_tokens will always produce the same logits.
            # -------------------------------------------------------------- #

            # Map: tuple(inp_tokens) → row index in the unique-batch array
            unique_inp_map: dict[tuple[int, ...], int] = {}
            unique_inp_list: list[list[int]] = []
            item_to_unique: list[int] = []  # chunk_idx → unique_batch_row

            for inp_tokens in inp_token_lists:
                key = tuple(inp_tokens)
                if key not in unique_inp_map:
                    unique_inp_map[key] = len(unique_inp_list)
                    unique_inp_list.append(inp_tokens)
                item_to_unique.append(unique_inp_map[key])

            unique_inplens = [len(t) for t in unique_inp_list]
            unique_padding_len = max(unique_inplens)
            unique_batch_sz = len(unique_inp_list)

            dedup_ratio = len(chunk) / unique_batch_sz
            if dedup_ratio > 1.0:
                eval_logger.debug(
                    f"Context dedup: {len(chunk)} requests → "
                    f"{unique_batch_sz} unique forward passes "
                    f"({dedup_ratio:.1f}× reduction)"
                )

            # Build input arrays for the deduplicated batch
            ids_dtype = self._input_ids_dtype
            input_ids = np.zeros(
                (unique_batch_sz, unique_padding_len), dtype=ids_dtype
            )
            attention_mask = np.zeros(
                (unique_batch_sz, unique_padding_len), dtype=ids_dtype
            )
            position_ids = np.zeros(
                (unique_batch_sz, unique_padding_len), dtype=ids_dtype
            )

            for i, (inp_tokens, inplen) in enumerate(
                zip(unique_inp_list, unique_inplens)
            ):
                input_ids[i, :inplen] = inp_tokens
                attention_mask[i, :inplen] = 1
                position_ids[i, :inplen] = np.arange(inplen, dtype=ids_dtype)

            # -------------------------------------------------------------- #
            # ORT forward pass on the deduplicated batch
            # -------------------------------------------------------------- #
            feed: dict[str, np.ndarray] = {"input_ids": input_ids}
            if self._has_attention_mask:
                feed["attention_mask"] = attention_mask
            if self._has_position_ids:
                feed["position_ids"] = position_ids
            if self._kv_input_meta:
                feed.update(self._build_empty_kv_cache(unique_batch_sz))

            ort_outputs = self.session.run(
                output_names=[self._logits_output_name],
                input_feed=feed,
            )
            # logits: [unique_batch_sz, unique_padding_len, vocab_size]
            # Cast to float32 for numerical stability in log_softmax.
            # fp16 models return float16 logits from ORT; computing log_softmax
            # in float16 can cause underflow/overflow for large vocab sizes
            # (128K for Llama-3.2), degrading accuracy.
            logits: np.ndarray = ort_outputs[0].astype(np.float32)

            # -------------------------------------------------------------- #
            # Extract per-item scores (fan out from deduplicated logits).
            #
            # Opt 1: Selective log_softmax — slice to continuation positions
            # before computing softmax (100–500× cheaper than full tensor).
            # -------------------------------------------------------------- #
            for i, (
                (request_str, _, _),
                cont_toks,
            ) in enumerate(zip(chunk, cont_toks_list)):
                contlen = len(cont_toks)

                # Look up which row in the deduplicated logits array to use
                unique_row = item_to_unique[i]
                inplen = unique_inplens[unique_row]

                # Account for right-padding: real tokens occupy [0:inplen].
                # Continuation logits are at positions [inplen-contlen:inplen].
                ctx_len = inplen + (logits.shape[1] - unique_padding_len)

                # Slice raw logits to continuation positions only: [contlen, vocab]
                cont_logits = logits[unique_row, ctx_len - contlen : ctx_len, :]

                # log_softmax on the tiny slice — much cheaper than full tensor
                cont_log_probs = _log_softmax(cont_logits, axis=-1)

                # Gather log-prob at each actual continuation token ID
                cont_ids = np.array(cont_toks, dtype=np.int64)  # [contlen]
                token_logprobs = cont_log_probs[
                    np.arange(contlen), cont_ids
                ]  # [contlen]

                # Sum log-probs → total log-probability of the continuation
                logprob = float(token_logprobs.sum())

                # Greedy check: would the model have predicted these tokens?
                is_greedy = bool(
                    (cont_log_probs.argmax(axis=-1) == cont_ids).all()
                )

                answer = (logprob, is_greedy)
                res.append(answer)

                # Cache hook (no-op if caching is disabled)
                if request_str is not None:
                    self.cache_hook.add_partial(
                        "loglikelihood", request_str, answer
                    )

                pbar.update(1)

        pbar.close()

        # Restore original request order
        return re_ord.get_original(res)

    # ---------------------------------------------------------------------- #
    # EdgeLLM scoring: _loglikelihood_tokens_edgellm
    # ---------------------------------------------------------------------- #

    def _loglikelihood_tokens_edgellm(
        self,
        requests: list[tuple[tuple[str, str], list[int], list[int]]],
        disable_tqdm: bool = False,
    ) -> list[tuple[float, bool]]:
        """Score continuations for EdgeLLM models using KV-cache decode.

        EdgeLLM models output only ONE logit per forward pass (the gathered
        position specified by ``last_token_ids``).  Standard batched scoring
        with full-sequence logits is therefore not possible.

        Strategy
        --------
        For each unique ``context_enc``:
          1. **Prefill** the context once → logit at position ``len(ctx)-1``
             (predicts the first continuation token) + KV cache.
          2. Score ``cont[0]`` for all continuations from the shared prefill
             logit (no extra forward pass needed).
          3. For multi-token continuations (cont_len > 1): advance all N
             continuations **in parallel** (batch=N) at each decode step,
             rather than token-by-token for each continuation separately.
             This reduces ``N × (k-1)`` sequential batch=1 passes to
             ``(k-1)`` batched passes (batch=N), giving ~N× better GPU
             utilisation for arc_easy / hellaswag style tasks.

        For 1-token continuations (MMLU/ARC answer letters) only ONE prefill
        per question is needed — 4-5× cheaper than the standard path.
        """
        from tqdm import tqdm
        from collections import defaultdict

        # Group: context tuple → list of (original_idx, req_str, cont_enc)
        ctx_groups: dict[
            tuple[int, ...], list[tuple[int, tuple | None, list[int]]]
        ] = defaultdict(list)
        for i, (req_str, ctx_enc, cont_enc) in enumerate(requests):
            ctx_groups[tuple(ctx_enc)].append((i, req_str, cont_enc))

        results: dict[int, tuple[float, bool]] = {}

        pbar = tqdm(
            total=len(requests),
            disable=disable_tqdm,
            desc="OnnxLM (EdgeLLM) loglikelihood",
        )

        for ctx_key, items in ctx_groups.items():
            ctx_enc = list(ctx_key)[-self.max_length:]
            ctx_len = len(ctx_enc)

            # ── Prefill: one forward pass over the full context ───────────────
            ctx_ids = np.array([ctx_enc], dtype=np.int64)          # [1, ctx_len]
            prefill_logits, ctx_kv = self._run_edgellm_step(ctx_ids)

            # ── Prepare valid continuations ──────────────────────────────────
            valid: list[tuple[int, tuple | None, list[int]]] = []
            for orig_idx, req_str, cont_enc in items:
                max_cont = self.max_length - ctx_len
                cont_enc = cont_enc[:max_cont] if max_cont > 0 else []
                if not cont_enc:
                    results[orig_idx] = (float("-inf"), False)
                    pbar.update(1)
                else:
                    valid.append((orig_idx, req_str, cont_enc))

            if not valid:
                continue

            # ── Score first token from shared prefill logits ─────────────────
            # Avoid recomputing log_softmax for every continuation.
            prefill_log_probs = _log_softmax(prefill_logits, axis=-1)
            prefill_argmax    = int(np.argmax(prefill_logits))

            total_lps  = np.zeros(len(valid), dtype=np.float64)
            is_greedys = np.ones (len(valid), dtype=bool)
            conts      = [cont_enc for _, _, cont_enc in valid]

            for j, cont_enc in enumerate(conts):
                total_lps[j]  += float(prefill_log_probs[cont_enc[0]])
                if prefill_argmax != cont_enc[0]:
                    is_greedys[j] = False

            # ── Batched decode for multi-token continuations ─────────────────
            # All continuations share ctx_kv as the common past.  Advance them
            # in lock-step: at step s we feed cont[s-1] for every active item
            # (those with cont_len > s) together in one batch=N forward pass,
            # then score cont[s] from the returned logits.
            #
            # KV-cache management:
            #   • Step 1: all items use ctx_kv (shared, replicated to batch=N)
            #   • Step s>1: each item has diverged; maintain per-item kv list
            #     and stack along batch dimension before each decode call.
            max_cont_len = max(len(c) for c in conts)

            if max_cont_len > 1:
                # Per-item KV-cache (starts as ctx_kv for everyone)
                item_kvs: list[dict] = [None] * len(valid)  # populated on first decode

                for step in range(1, max_cont_len):
                    # Indices of items that still have a token at position `step`
                    active_idx = [j for j, c in enumerate(conts) if step < len(c)]
                    if not active_idx:
                        break

                    n_active = len(active_idx)
                    # Input token for each active item: the token at step-1
                    step_input = np.array(
                        [[conts[j][step - 1]] for j in active_idx], dtype=np.int64
                    )  # [n_active, 1]
                    past_len = ctx_len + step - 1

                    if step == 1:
                        # All items share the same ctx_kv; replicate for batch
                        batch_kv = self._replicate_kv(ctx_kv, n_active)
                    else:
                        batch_kv = self._stack_kv([item_kvs[j] for j in active_idx])

                    # One batched decode pass
                    batch_logits, batch_new_kv = self._run_edgellm_step(
                        step_input, batch_kv, past_len
                    )
                    # _run_edgellm_step squeezes to [vocab] when batch=1; ensure 2D
                    if batch_logits.ndim == 1:
                        batch_logits = batch_logits[np.newaxis, :]
                    # batch_logits: [n_active, vocab_size]

                    # Score cont[step] for each active item
                    for out_pos, j in enumerate(active_idx):
                        tok = conts[j][step]
                        lp_row = _log_softmax(batch_logits[out_pos], axis=-1)
                        total_lps[j]  += float(lp_row[tok])
                        if int(np.argmax(batch_logits[out_pos])) != tok:
                            is_greedys[j] = False

                    # Unstack per-item KV for next step
                    for out_pos, j in enumerate(active_idx):
                        item_kvs[j] = self._slice_kv(batch_new_kv, out_pos)

            # ── Store results ────────────────────────────────────────────────
            for j, (orig_idx, req_str, _) in enumerate(valid):
                answer = (float(total_lps[j]), bool(is_greedys[j]))
                results[orig_idx] = answer
                if req_str is not None:
                    self.cache_hook.add_partial("loglikelihood", req_str, answer)
                pbar.update(1)

        pbar.close()
        return [results[i] for i in range(len(requests))]

    # ---------------------------------------------------------------------- #
    # EdgeLLM KV-cache helpers for batched continuation decode
    # ---------------------------------------------------------------------- #

    def _replicate_kv(self, kv: dict, n: int) -> dict:
        """Replicate a batch=1 KV-cache *n* times along the batch dimension.

        Used before the first batched decode step when all continuations share
        the same context KV-cache.
        """
        if self._use_iobinding:
            import torch
            return {k: v.expand(n, -1, -1, -1).contiguous() for k, v in kv.items()}
        # numpy path: [1, heads, seq, dim] → [n, heads, seq, dim]
        return {k: np.repeat(v, n, axis=0) for k, v in kv.items()}

    def _stack_kv(self, kv_list: list[dict]) -> dict:
        """Stack a list of batch=1 KV-cache dicts into a single batch=N dict."""
        keys = kv_list[0].keys()
        if self._use_iobinding:
            import torch
            return {k: torch.cat([kv[k] for kv in kv_list], dim=0) for k in keys}
        return {k: np.concatenate([kv[k] for kv in kv_list], axis=0) for k in keys}

    def _slice_kv(self, batch_kv: dict, idx: int) -> dict:
        """Extract a single-item (batch=1) KV-cache at position *idx*."""
        if self._use_iobinding:
            return {k: v[idx : idx + 1] for k, v in batch_kv.items()}
        return {k: v[idx : idx + 1] for k, v in batch_kv.items()}

    # ---------------------------------------------------------------------- #
    # Perplexity: loglikelihood_rolling
    # ---------------------------------------------------------------------- #

    def loglikelihood_rolling(
        self,
        requests: list["Instance"],
        disable_tqdm: bool = False,
    ) -> list[float]:
        """Compute full-document log-likelihood for perplexity tasks.

        Long documents are chunked into overlapping windows of
        ``self.max_length`` tokens.  Each token is scored exactly once
        (using the maximum available context).

        Args:
            requests: List of ``Instance`` objects whose ``args`` is a
                ``(string,)`` tuple.
            disable_tqdm: Suppress progress bar.

        Returns:
            List of total log-likelihoods (one float per request).
        """
        from tqdm import tqdm
        from lm_eval import utils as lm_utils

        # Collect all rolling windows across all requests
        all_windows: list[tuple[int, tuple]] = []
        request_window_counts: list[int] = []

        for req_idx, (string,) in enumerate(
            tqdm(
                [req.args for req in requests],
                disable=disable_tqdm,
                desc="Building rolling windows",
            )
        ):
            rolling_token_windows = list(
                map(
                    lm_utils.make_disjoint_window,
                    lm_utils.get_rolling_token_windows(
                        token_list=self.tok_encode(string),
                        prefix_token=self.prefix_token_id,
                        max_seq_len=self.max_length,
                        context_len=1,
                    ),
                )
            )

            # Each window is (context_enc, continuation_enc)
            # Wrap as (None, context_enc, continuation_enc) for
            # _loglikelihood_tokens (None = no cache key)
            windows = [(None,) + w for w in rolling_token_windows]
            all_windows.extend((req_idx, w) for w in windows)
            request_window_counts.append(len(windows))

        # Score all windows
        all_nlls: list[tuple[int, tuple[float, bool]]] = []
        for i in range(0, len(all_windows), self.batch_size):
            batch = all_windows[i : i + self.batch_size]
            batch_indices, batch_windows = zip(*batch)
            batch_nlls = self._loglikelihood_tokens(
                requests=list(batch_windows),
                disable_tqdm=True,
                override_bs=len(batch_windows),
            )
            all_nlls.extend(zip(batch_indices, batch_nlls))

        # Reconstruct per-request log-likelihoods by summing window scores
        loglikelihoods: list[float] = []
        current_idx = 0
        for req_idx, window_count in enumerate(request_window_counts):
            window_nlls = all_nlls[current_idx : current_idx + window_count]
            total_ll = sum(nll[0] for _, nll in window_nlls)
            loglikelihoods.append(total_ll)
            current_idx += window_count

            # Cache hook
            string = requests[req_idx].args[0]
            self.cache_hook.add_partial(
                "loglikelihood_rolling", (string,), total_ll
            )

        return loglikelihoods

    # ---------------------------------------------------------------------- #
    # Generation: generate_until
    # ---------------------------------------------------------------------- #

    def _greedy_sample(self, logits_last: np.ndarray) -> int:
        """Return the argmax token ID from the last-position logits.

        Args:
            logits_last: float array of shape ``[vocab_size]``.

        Returns:
            Integer token ID with the highest logit.
        """
        return int(np.argmax(logits_last))

    def _temperature_sample(
        self, logits_last: np.ndarray, temperature: float
    ) -> int:
        """Sample a token ID from a temperature-scaled softmax distribution.

        Args:
            logits_last: float array of shape ``[vocab_size]``.
            temperature: Positive float; values < 1 sharpen, > 1 flatten.

        Returns:
            Sampled integer token ID.
        """
        scaled = logits_last.astype(np.float64) / max(temperature, 1e-8)
        # Numerically stable softmax
        scaled -= scaled.max()
        probs = np.exp(scaled)
        probs /= probs.sum()
        return int(np.random.choice(len(probs), p=probs))

    def _ort_forward_single(
        self, input_ids: np.ndarray
    ) -> np.ndarray:
        """Run one ORT forward pass and return the last-position logits.

        Args:
            input_ids: int64 array of shape ``[1, seq_len]``.

        Returns:
            float32 array of shape ``[vocab_size]`` — logits at the last
            non-padding position.
        """
        seq_len = input_ids.shape[1]
        ids_dtype = self._input_ids_dtype

        # Cast input_ids to the model's expected dtype
        ids = input_ids.astype(ids_dtype)
        attn = np.ones_like(ids)
        pos = np.arange(seq_len, dtype=ids_dtype).reshape(1, seq_len)

        feed: dict[str, np.ndarray] = {"input_ids": ids}
        if self._has_attention_mask:
            feed["attention_mask"] = attn
        if self._has_position_ids:
            feed["position_ids"] = pos
        if self._kv_input_meta:
            feed.update(self._build_empty_kv_cache(1))

        ort_out = self.session.run(
            output_names=[self._logits_output_name],
            input_feed=feed,
        )
        # logits: [1, seq_len, vocab_size] → take last position, cast to float32
        return ort_out[0][0, -1, :].astype(np.float32)  # [vocab_size]

    def generate_until(
        self,
        requests: list["Instance"],
        disable_tqdm: bool = False,
    ) -> list[str]:
        """Autoregressive text generation for generative tasks (e.g. gsm8k).

        Implements greedy decoding (default) and temperature sampling.
        Generation stops when a stop sequence is produced or ``max_gen_toks``
        tokens have been generated.

        Each request is processed individually (batch_size=1 for generation)
        because autoregressive generation with variable-length KV-cache is
        not trivially batchable without a KV-cache implementation.

        Args:
            requests: List of ``Instance`` objects.  Each ``Instance.args``
                is a ``(context, gen_kwargs)`` tuple where ``gen_kwargs`` is
                a dict that may contain:

                * ``until`` (str | list[str]): Stop sequences.
                * ``max_gen_toks`` / ``max_new_tokens``: Max tokens to generate.
                * ``do_sample`` (bool): Use sampling instead of greedy.
                * ``temperature`` (float): Sampling temperature.

            disable_tqdm: Suppress progress bar.

        Returns:
            List of generated strings (one per request), with stop sequences
            stripped and leading/trailing whitespace removed.
        """
        from tqdm import tqdm
        from lm_eval.models.utils import (
            handle_stop_sequences,
            normalize_gen_kwargs,
            postprocess_generated_text,
            Collator,
        )

        res: list[str] = []

        # EOS string used as a default stop sequence
        eos_str: str = self.tok_decode(
            [self.eot_token_id], skip_special_tokens=False
        )

        # ------------------------------------------------------------------ #
        # Sort requests by context length (descending) to process longest
        # first — consistent with loglikelihood ordering.
        # ------------------------------------------------------------------ #
        def _collate(req: tuple[str, dict]) -> tuple[int, str]:
            toks = self.tok_encode(req[0])
            return -len(toks), req[0]

        re_ord = Collator(
            [req.args for req in requests],
            sort_fn=_collate,
            group_by="gen_kwargs",
            group_fn=lambda x: x[1],
        )

        pbar = tqdm(
            total=len(requests),
            disable=disable_tqdm,
            desc="OnnxLM generate_until",
        )

        for chunk in re_ord.get_batched(n=self.batch_size, batch_fn=None):
            contexts, all_gen_kwargs = zip(*chunk)
            # All items in a chunk share the same gen_kwargs (enforced by
            # group_by="gen_kwargs" in the Collator).
            gen_kwargs = all_gen_kwargs[0]

            # Normalise generation kwargs
            kwargs = normalize_gen_kwargs(gen_kwargs, self.max_gen_toks)
            until: list[str] = handle_stop_sequences(
                kwargs.pop("until", None), eos=eos_str
            )
            max_gen_toks: int = kwargs.pop("max_gen_toks", self.max_gen_toks)
            do_sample: bool = bool(kwargs.pop("do_sample", False))
            temperature: float = float(kwargs.pop("temperature", 1.0))

            # Maximum context length (leave room for generation)
            max_ctx_len: int = self.max_length - max_gen_toks

            for context in contexts:
                # ---------------------------------------------------------- #
                # Encode context, left-truncate if needed
                # ---------------------------------------------------------- #
                ctx_ids: list[int] = self.tok_encode(context)
                if len(ctx_ids) > max_ctx_len:
                    ctx_ids = ctx_ids[-max_ctx_len:]

                generated_ids: list[int] = []
                stop_hit = False

                if self._is_edgellm:
                    # ──────────────────────────────────────────────────────── #
                    # EdgeLLM generation: prefill once, then KV-cache decode.
                    # ──────────────────────────────────────────────────────── #
                    ctx_arr     = np.array([ctx_ids], dtype=np.int64)
                    curr_logits, curr_kv = self._run_edgellm_step(ctx_arr)
                    curr_past = len(ctx_ids)

                    for _ in range(max_gen_toks):
                        if do_sample and temperature > 0.0:
                            next_tok = self._temperature_sample(curr_logits, temperature)
                        else:
                            next_tok = self._greedy_sample(curr_logits)

                        if next_tok == self.eot_token_id:
                            stop_hit = True
                            break

                        generated_ids.append(next_tok)
                        decoded_so_far = self.tok_decode(
                            generated_ids, skip_special_tokens=False
                        )
                        for stop_seq in until:
                            if stop_seq and stop_seq in decoded_so_far:
                                stop_hit = True
                                break
                        if stop_hit:
                            break

                        curr_logits, curr_kv = self._run_edgellm_step(
                            np.array([[next_tok]], dtype=np.int64), curr_kv, curr_past
                        )
                        curr_past += 1

                else:
                    # ──────────────────────────────────────────────────────── #
                    # Standard generation: full-sequence forward pass each step.
                    # ──────────────────────────────────────────────────────── #
                    current_ids: list[int] = list(ctx_ids)

                    for _ in range(max_gen_toks):
                        input_arr = np.array(
                            [current_ids], dtype=np.int64
                        )  # [1, seq_len]

                        last_logits = self._ort_forward_single(input_arr)

                        if do_sample and temperature > 0.0:
                            next_tok = self._temperature_sample(
                                last_logits, temperature
                            )
                        else:
                            next_tok = self._greedy_sample(last_logits)

                        generated_ids.append(next_tok)

                        if next_tok == self.eot_token_id:
                            stop_hit = True
                            break

                        current_ids.append(next_tok)

                        decoded_so_far = self.tok_decode(
                            generated_ids, skip_special_tokens=False
                        )
                        for stop_seq in until:
                            if stop_seq and stop_seq in decoded_so_far:
                                stop_hit = True
                                break
                        if stop_hit:
                            break

                # ---------------------------------------------------------- #
                # Decode and post-process
                # ---------------------------------------------------------- #
                generated_text = self.tok_decode(
                    generated_ids, skip_special_tokens=True
                )
                generated_text = postprocess_generated_text(
                    generation=generated_text,
                    stop=until,
                    think_end_token=None,
                )

                res.append(generated_text)

                self.cache_hook.add_partial(
                    "generate_until", (context, gen_kwargs), generated_text
                )
                pbar.update(1)

        pbar.close()

        return re_ord.get_original(res)

    # ---------------------------------------------------------------------- #
    # Informational helpers
    # ---------------------------------------------------------------------- #

    def get_model_info(self) -> dict[str, Any]:
        """Return metadata about this model for inclusion in result logs."""
        return {
            "model_type": "onnx",
            "onnx_model_path": self.pretrained,
            "tokenizer_name": self.tokenizer_name,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "ort_providers": self.session.get_providers(),
        }
