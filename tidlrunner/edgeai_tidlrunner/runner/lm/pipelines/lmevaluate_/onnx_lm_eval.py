"""
Config-driven ONNX LM evaluation backends.

Replaces the monolithic OnnxLM / OnnxVLMModel classes with thin wrappers
around UnifiedInference (from lmdemo_/).  All model loading, session
management, KV-cache handling, and provider resolution are delegated to
UnifiedInference — no model-specific code here.

Classes
-------
OnnxLMEval
    lm_eval.TemplateLM backend for LLM accuracy tasks (MMLU, ARC, HellaSwag,
    GSM8K, …).  Handles standard full-sequence models and EdgeLLM
    last-token-gather models uniformly via pipeline_config.json flags.

OnnxVLMEval
    lmms_eval.api.model.lmms backend for VLM multimodal tasks (MME, MMBench,
    VQA, MMMU, …).  Delegates generate_until() to UnifiedInference.generate().
"""

from __future__ import annotations

import io
import sys
import contextlib
import logging
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

if TYPE_CHECKING:
    from lm_eval.api.instance import Instance

eval_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Conditional base-class imports — static inheritance, optional dependencies
# ---------------------------------------------------------------------------

try:
    from lm_eval.api.model import TemplateLM as _TemplateLM
    _HAS_LM_EVAL = True
except ImportError:
    _TemplateLM = object   # type: ignore[assignment,misc]
    _HAS_LM_EVAL = False

try:
    from lmms_eval.api.model import lmms as _LmmsBase
    _HAS_LMMS_EVAL = True
except ImportError:
    _LmmsBase = object     # type: ignore[assignment,misc]
    _HAS_LMMS_EVAL = False

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax."""
    x_max = np.max(x, axis=axis, keepdims=True)
    shifted = x - x_max
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - log_sum_exp


def _make_empty_kv_batch(cfg, batch_size: int) -> dict:
    """Empty KV-cache tensors of shape [batch_size, heads, 0, head_dim]."""
    if cfg.num_layers == 0:
        return {}
    dtype = np.float32 if cfg.kv_dtype == "float32" else np.float16
    cache = {}
    for i in range(cfg.num_layers):
        k = cfg.kv_input_key_pattern.replace("{i}", str(i))
        v = cfg.kv_input_value_pattern.replace("{i}", str(i))
        empty = np.zeros((batch_size, cfg.num_kv_heads, 0, cfg.head_dim), dtype=dtype)
        cache[k] = empty
        cache[v] = empty
    return cache


@contextlib.contextmanager
def _silent():
    """Suppress stdout for generation (UnifiedInference.generate prints tokens)."""
    buf = io.StringIO()
    try:
        sys.stdout = buf
        yield
    finally:
        sys.stdout = sys.__stdout__


def _load_unified_inference(pipeline_config_path: str, model_dir: str, verbose: bool = False):
    """Load UnifiedInference from the shared blocks/inference package."""
    from edgeai_tidlrunner.runner.lm.blocks.inference.unified_inference import UnifiedInference
    from edgeai_tidlrunner.runner.lm.blocks.inference.config import ModelZooConfig
    from edgeai_tidlrunner.runner.lm.blocks.inference.loader import OnnxComponentLoader
    from edgeai_tidlrunner.runner.lm.blocks.inference.utils import (
        KVCacheManager, PositionIDsBuilder, TokenSampler, PromptFormatter, ImagePreprocessor,
    )

    # Pass model_dir so ${model_dir} in central configs resolves correctly
    cfg = ModelZooConfig(pipeline_config_path, model_dir=model_dir)
    engine = UnifiedInference.__new__(UnifiedInference)
    engine.verbose = verbose
    engine.cfg = cfg
    engine.sessions = OnnxComponentLoader(cfg, verbose=verbose).load_all()
    engine._introspect_decoder()
    engine._preprocess_plugin = engine._load_preprocess_plugin(cfg)
    engine._load_tokenizer_processor()
    cfg.patch_token_ids_from_files()
    engine._embed_weight = None
    engine._load_embed_weight()
    engine.kv_manager  = KVCacheManager(cfg)
    engine.pos_builder = PositionIDsBuilder(cfg)
    engine.sampler     = TokenSampler(cfg)
    engine.formatter   = PromptFormatter(cfg, engine.tokenizer, verbose)
    engine.image_preprocessor = ImagePreprocessor(engine.processor, engine._preprocess_plugin)
    return engine


# ---------------------------------------------------------------------------
# OnnxLMEval — lm_eval backend
# ---------------------------------------------------------------------------

class OnnxLMEval(_TemplateLM):
    """Config-driven lm_eval backend for LLM tasks.

    Wraps UnifiedInference so all model-loading and inference details live in
    lmdemo_/.  The scoring methods dispatch on pipeline_config logits_selection:
      - "full_seq"          → one batched ORT pass, reads all continuation positions
      - "last_token_gather" → EdgeLLM: prefill once + decode steps per continuation token
    """

    def __init__(
        self,
        pipeline_config_path: str,
        model_dir: str,
        batch_size: int = 16,
        max_length: int = 4096,
        max_gen_toks: int = 256,
        **_kwargs,
    ):
        if not _HAS_LM_EVAL:
            raise ImportError("lm_eval not found. Install with: pip install lm_eval")
        super().__init__()

        self.engine       = _load_unified_inference(pipeline_config_path, model_dir)
        self.batch_size   = int(batch_size)
        self.max_length   = int(max_length)
        self.max_gen_toks = int(max_gen_toks)

        # Detect output shape from the actual decoder session — model-specific,
        # works regardless of what the config says.
        self._single_pos_output = self._detect_single_pos_output()

        eval_logger.info(
            f"OnnxLMEval ready | model={model_dir} "
            f"single_pos_output={self._single_pos_output} "
            f"batch_size={self.batch_size} max_length={self.max_length}"
        )

    def _detect_single_pos_output(self) -> bool:
        """Return True when the decoder outputs [B, 1, vocab] (EdgeLLM gather).

        Inspects the actual ONNX session output metadata so the detection is
        model-specific and not reliant on a config string. Handles:
          - [B, 1, vocab]        → True  (EdgeLLM: last-token gather)
          - [B, seq_len, vocab]  → False (standard HF-ONNX: full sequence)
          - [B, N, vocab]        → False for any fixed N > 1
        """
        decoder = self.engine.sessions.get("decoder")
        if decoder is None:
            return False
        logits_name = getattr(self.engine, "_logits_output_name",
                               next((o.name for o in decoder.get_outputs() if "logit" in o.name.lower()), None))
        for out in decoder.get_outputs():
            if out.name == logits_name:
                shape = out.shape    # e.g. ['batch', 1, 50000] or ['batch', 'seq', 50000]
                if len(shape) >= 2 and isinstance(shape[1], int) and shape[1] == 1:
                    return True
                return False
        return False

    # ------------------------------------------------------------------
    # TemplateLM required interface
    # ------------------------------------------------------------------

    @property
    def eot_token_id(self) -> int:
        eos = self.engine.cfg.eos_token_ids
        return eos[0] if eos else self.engine.tokenizer.eos_token_id

    @property
    def prefix_token_id(self) -> int:
        tok_bos = getattr(self.engine.tokenizer, "bos_token_id", None)
        return tok_bos if tok_bos is not None else self.eot_token_id

    @property
    def tokenizer_name(self) -> str:
        return getattr(self.engine.tokenizer, "name_or_path", "unknown")

    def tok_encode(self, string: str, add_special_tokens: bool | None = None,
                   left_truncate_len: int | None = None, **_) -> list[int]:
        kw: dict = {}
        if add_special_tokens is not None:
            kw["add_special_tokens"] = add_special_tokens
        tokens = self.engine.tokenizer.encode(string, **kw)
        if left_truncate_len is not None:
            tokens = tokens[-left_truncate_len:]
        return tokens

    def tok_decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        return self.engine.tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)

    # ------------------------------------------------------------------
    # Core scoring
    # ------------------------------------------------------------------

    def _loglikelihood_tokens(
        self,
        requests: list,
        disable_tqdm: bool = False,
        override_bs: int | None = None,
    ) -> list[tuple[float, bool]]:
        from lm_eval.models.utils import Collator

        # Route on actual model output shape, not config string:
        #   [B, 1, vocab]   → EdgeLLM single-position gather → prefill + decode loop
        #   [B, seq, vocab] → standard full-sequence → one batched pass
        if self._single_pos_output:
            return self._score_edgellm(requests, disable_tqdm=disable_tqdm)
        return self._score_standard(requests, disable_tqdm=disable_tqdm,
                                    override_bs=override_bs)

    # ------------------------------------------------------------------
    # Standard path (full_seq logits) — one ORT pass per batch
    # ------------------------------------------------------------------

    def _score_standard(self, requests, disable_tqdm=False, override_bs=None):
        from lm_eval.models.utils import Collator

        res: list[tuple[float, bool]] = []
        engine = self.engine

        def _collate(req):
            return -len(req[1] + req[2]), tuple(req[1] + req[2])

        re_ord = Collator(requests, sort_fn=_collate, group_by=None)
        batch_size = override_bs or self.batch_size

        pbar = tqdm(total=len(requests), disable=disable_tqdm,
                    desc="OnnxLMEval loglikelihood")

        for chunk in re_ord.get_batched(n=batch_size, batch_fn=None):
            inp_lists: list[list[int]] = []
            cont_list: list[list[int]] = []
            for _, ctx_enc, cont_enc in chunk:
                inp = (ctx_enc + cont_enc)[-(self.max_length + 1):][:-1]
                inp_lists.append(inp)
                cont_list.append(cont_enc)

            # Context deduplication
            uniq_map: dict[tuple, int] = {}
            uniq_list: list[list[int]] = []
            item2uniq: list[int] = []
            for inp in inp_lists:
                key = tuple(inp)
                if key not in uniq_map:
                    uniq_map[key] = len(uniq_list)
                    uniq_list.append(inp)
                item2uniq.append(uniq_map[key])

            uniq_lens = [len(t) for t in uniq_list]
            pad_len   = max(uniq_lens)
            B         = len(uniq_list)

            ids      = np.zeros((B, pad_len), dtype=np.int64)
            attn     = np.zeros((B, pad_len), dtype=np.int64)
            pos_ids  = np.zeros((B, pad_len), dtype=np.int64)
            for i, (tokens, tlen) in enumerate(zip(uniq_list, uniq_lens)):
                ids[i, :tlen] = tokens
                attn[i, :tlen] = 1
                pos_ids[i, :tlen] = np.arange(tlen, dtype=np.int64)

            # Embed if model uses inputs_embeds
            uses_embed = engine._uses_embeds or engine._embed_weight is not None or \
                         "embed_tokens" in engine.sessions
            if uses_embed:
                curr_input = engine._run_embed_tokens(ids)
                is_embeds  = True
            else:
                curr_input = ids
                is_embeds  = False

            kv_cache  = _make_empty_kv_batch(engine.cfg, B)
            attn_in   = attn    if engine._needs_attn_mask else None
            pos_in    = pos_ids if engine._needs_pos_ids   else None
            dec_in    = engine._build_decoder_inputs(curr_input, is_embeds, attn_in, pos_in, kv_cache)
            logits, _ = engine._run_decoder(dec_in)
            logits    = logits.astype(np.float32)   # [B, seq, vocab]

            for i, ((req_str, _, _), cont_toks) in enumerate(zip(chunk, cont_list)):
                row     = item2uniq[i]
                inplen  = uniq_lens[row]
                contlen = len(cont_toks)
                ctx_len = inplen + (logits.shape[1] - pad_len)

                cont_logits    = logits[row, ctx_len - contlen : ctx_len, :]
                cont_log_probs = _log_softmax(cont_logits, axis=-1)
                cont_ids_arr   = np.array(cont_toks, dtype=np.int64)
                token_lps      = cont_log_probs[np.arange(contlen), cont_ids_arr]
                logprob        = float(token_lps.sum())
                is_greedy      = bool((cont_log_probs.argmax(-1) == cont_ids_arr).all())

                answer = (logprob, is_greedy)
                res.append(answer)
                if req_str is not None:
                    self.cache_hook.add_partial("loglikelihood", req_str, answer)
                pbar.update(1)

        pbar.close()
        return re_ord.get_original(res)

    # ------------------------------------------------------------------
    # EdgeLLM path (last_token_gather) — prefill + per-step decode
    # ------------------------------------------------------------------

    def _score_edgellm(self, requests, disable_tqdm=False):
        engine = self.engine

        # Group by shared context
        ctx_groups: dict[tuple, list] = defaultdict(list)
        for i, (req_str, ctx_enc, cont_enc) in enumerate(requests):
            ctx_groups[tuple(ctx_enc)].append((i, req_str, cont_enc))

        results: dict[int, tuple[float, bool]] = {}

        pbar = tqdm(total=len(requests), disable=disable_tqdm,
                    desc="OnnxLMEval (EdgeLLM) loglikelihood")

        for ctx_key, items in ctx_groups.items():
            ctx_enc = list(ctx_key)[-self.max_length:]
            ctx_len = len(ctx_enc)

            # Prefill
            ctx_ids = np.array([ctx_enc], dtype=np.int64)  # [1, ctx_len]
            prefill_logits, prefill_kv = self._edgellm_step(ctx_ids, None, 0)

            valid = []
            for orig_idx, req_str, cont_enc in items:
                max_c = self.max_length - ctx_len
                cont_enc = cont_enc[:max_c] if max_c > 0 else []
                if not cont_enc:
                    results[orig_idx] = (float("-inf"), False)
                    pbar.update(1)
                else:
                    valid.append((orig_idx, req_str, cont_enc))

            if not valid:
                continue

            prefill_lps    = _log_softmax(prefill_logits, axis=-1)
            prefill_argmax = int(np.argmax(prefill_logits))
            total_lps      = np.zeros(len(valid), dtype=np.float64)
            is_greedys     = np.ones(len(valid), dtype=bool)
            conts          = [c for _, _, c in valid]

            for j, cont_enc in enumerate(conts):
                total_lps[j] += float(prefill_lps[cont_enc[0]])
                if prefill_argmax != cont_enc[0]:
                    is_greedys[j] = False

            # Decode remaining continuation tokens (one context at a time for simplicity)
            max_cont = max(len(c) for c in conts)
            if max_cont > 1:
                for j, cont_enc in enumerate(conts):
                    kv = prefill_kv
                    past = ctx_len
                    for step in range(1, len(cont_enc)):
                        tok_in = np.array([[cont_enc[step - 1]]], dtype=np.int64)
                        step_logits, kv = self._edgellm_step(tok_in, kv, past)
                        past += 1
                        step_lps = _log_softmax(step_logits, axis=-1)
                        total_lps[j] += float(step_lps[cont_enc[step]])
                        if int(np.argmax(step_logits)) != cont_enc[step]:
                            is_greedys[j] = False

            for j, (orig_idx, req_str, _) in enumerate(valid):
                answer = (float(total_lps[j]), bool(is_greedys[j]))
                results[orig_idx] = answer
                if req_str is not None:
                    self.cache_hook.add_partial("loglikelihood", req_str, answer)
                pbar.update(1)

        pbar.close()
        return [results[i] for i in range(len(requests))]

    def _edgellm_step(
        self,
        input_ids: np.ndarray,
        kv_cache: dict | None,
        past_len: int,
    ) -> tuple[np.ndarray, dict]:
        """One EdgeLLM forward pass; returns (logits_1d, new_kv).

        Position IDs must match what UnifiedInference._generation_loop() does:
          - past_len == 0 → PREFILL: shape [1, seq_len], values 0..seq_len-1
          - past_len  > 0 → DECODE:  shape [1, 1],       value  past_len
        Using decode-step IDs for the prefill (past_len=0 but seq_len>1) was
        the critical bug: it fed [[0]] as position IDs for a full context,
        encoding every token at position 0 and producing wrong logits.
        """
        engine = self.engine
        if kv_cache is None:
            kv_cache = _make_empty_kv_batch(engine.cfg, 1)

        embeds    = engine._run_embed_tokens(input_ids)
        is_embeds = True
        seq_len   = input_ids.shape[1]

        # Attention mask (all valid) — required by decoders that take attention_mask.
        # Prefill: full context [1, seq_len]; Decode: [1, past_len + 1].
        attn = None
        if engine._needs_attn_mask:
            if past_len == 0:
                attn = np.ones((1, seq_len), dtype=np.int64)
            else:
                attn = np.ones((1, past_len + 1), dtype=np.int64)

        if engine._needs_pos_ids:
            pos = engine.pos_builder.for_prefill(seq_len) if past_len == 0 \
                  else engine.pos_builder.for_decode_step(past_len)
        else:
            pos = None

        dec_in = engine._build_decoder_inputs(embeds, is_embeds, attn, pos, kv_cache)
        logits_raw, all_outputs = engine._run_decoder(dec_in)
        # EdgeLLM: logits shape [B, 1, vocab] → [vocab]
        logits = logits_raw[0, 0, :].astype(np.float32)
        new_kv = engine.kv_manager.update_from_outputs(all_outputs, engine._decoder_output_names)
        return logits, new_kv

    # ------------------------------------------------------------------
    # Generation (generative tasks: GSM8K, HumanEval, …)
    # ------------------------------------------------------------------

    def generate_until(self, requests: list, disable_tqdm: bool = False) -> list[str]:
        from tqdm import tqdm
        from lm_eval.models.utils import Collator

        res: list[str] = []

        def _collate(req):
            return -len(self.tok_encode(req[0])), req[0]

        re_ord = Collator(
            [req.args for req in requests],
            sort_fn=_collate,
            group_by="gen_kwargs",
            group_fn=lambda x: x[1],
        )
        pbar = tqdm(total=len(requests), disable=disable_tqdm,
                    desc="OnnxLMEval generate")

        for chunk in re_ord.get_batched(n=self.batch_size, batch_fn=None):
            contexts, all_gen_kwargs = zip(*chunk)
            gen_kwargs = all_gen_kwargs[0]
            max_gen = gen_kwargs.get("max_gen_toks") or gen_kwargs.get("max_new_tokens") or self.max_gen_toks
            temperature = gen_kwargs.get("temperature", 0.0)
            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]

            for context in contexts:
                with _silent():
                    text = self.engine.generate(
                        prompt=context,
                        max_new_tokens=int(max_gen),
                        temperature=float(temperature) if temperature else None,
                    )
                for stop in until:
                    if stop and stop in text:
                        text = text.split(stop)[0]
                res.append(text.strip())
                self.cache_hook.add_partial("generate_until", (context, gen_kwargs), text)
                pbar.update(1)

        pbar.close()
        return re_ord.get_original(res)

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        from tqdm import tqdm
        from lm_eval import utils as lm_utils

        all_windows: list[tuple[int, tuple]] = []
        counts: list[int] = []

        for req_idx, (string,) in enumerate(
            tqdm([req.args for req in requests], disable=disable_tqdm,
                 desc="Building rolling windows")
        ):
            windows = list(map(
                lm_utils.make_disjoint_window,
                lm_utils.get_rolling_token_windows(
                    token_list=self.tok_encode(string),
                    prefix_token=self.prefix_token_id,
                    max_seq_len=self.max_length,
                    context_len=1,
                ),
            ))
            wrapped = [(None,) + w for w in windows]
            all_windows.extend((req_idx, w) for w in wrapped)
            counts.append(len(windows))

        all_nlls: list[tuple[int, tuple[float, bool]]] = []
        for i in range(0, len(all_windows), self.batch_size):
            batch = all_windows[i : i + self.batch_size]
            idxs, wins = zip(*batch)
            nlls = self._loglikelihood_tokens(list(wins), disable_tqdm=True,
                                              override_bs=len(wins))
            all_nlls.extend(zip(idxs, nlls))

        loglikelihoods: list[float] = []
        cur = 0
        for req_idx, count in enumerate(counts):
            total = sum(nll[0] for _, nll in all_nlls[cur : cur + count])
            loglikelihoods.append(total)
            self.cache_hook.add_partial(
                "loglikelihood_rolling", (requests[req_idx].args[0],), total
            )
            cur += count
        return loglikelihoods


# ---------------------------------------------------------------------------
# OnnxVLMEval — lmms_eval backend
# ---------------------------------------------------------------------------

class OnnxVLMEval(_LmmsBase):
    """Config-driven lmms_eval backend for VLM multimodal tasks.

    Wraps UnifiedInference.generate() to serve lmms_eval's generate_until()
    interface — no lmms-eval-specific model code, no sys.argv mutation.

    Inherits from lmms_eval.api.model.lmms (static inheritance via conditional
    import), matching the pattern of the reference OnnxVLMModel.
    """

    is_simple = False   # Chat model — receives ChatMessages / 6-tuple requests

    def __init__(
        self,
        pipeline_config_path: str,
        model_dir: str,
        batch_size: int = 1,
        max_new_tokens: int = 512,
        **_kwargs,
    ):
        if not _HAS_LMMS_EVAL:
            raise ImportError("lmms_eval not found. Install with: pip install lmms_eval")
        super().__init__()

        self.engine          = _load_unified_inference(pipeline_config_path, model_dir)
        self._batch_size     = int(batch_size)
        self._max_new_tokens = int(max_new_tokens)
        self._rank           = 0
        self._world_size     = 1

    @property
    def tokenizer(self):        return self.engine.tokenizer
    @property
    def batch_size(self) -> int: return self._batch_size
    @property
    def device(self) -> str:     return "cpu"
    @property
    def rank(self) -> int:       return self._rank
    @property
    def world_size(self) -> int: return self._world_size
    @property
    def max_length(self) -> int:
        return self.engine.cfg.generation.get("max_new_tokens", 2048)

    def generate_until(self, requests: list) -> list[str]:
        from lmms_eval import utils
        from tqdm import tqdm

        results: list[str] = []

        def _collate(x): return x[0], x[0]

        re_ords = utils.Collator(
            [req.args for req in requests],
            _collate,
            group_fn=lambda x: x[2],
            grouping=True,
        )
        chunks = re_ords.get_batched(n=self._batch_size, batch_fn=None)
        pbar = tqdm(total=len(requests), disable=(self._rank != 0),
                    desc="OnnxVLMEval inference")

        for chunk in chunks:
            ctx, doc_to_messages, all_gen_kwargs, doc_id, task, split = zip(*chunk)
            gen_kwargs = dict(all_gen_kwargs[0])

            for idx, (ids, task_name, split_name) in enumerate(zip(doc_id, task, split)):
                doc = self.task_dict[task_name][split_name][ids]
                raw_messages = doc_to_messages[idx](doc)

                max_new = int(gen_kwargs.get("max_new_tokens", self._max_new_tokens))
                temperature = float(gen_kwargs.get("temperature", 0.0))

                with _silent():
                    answer = self._infer_one(raw_messages, gen_kwargs,
                                             max_new_tokens=max_new, temperature=temperature)

                until = gen_kwargs.get("until", [])
                if isinstance(until, str):
                    until = [until]
                for stop in until:
                    if stop and stop in answer:
                        answer = answer.split(stop)[0]

                results.append(answer.strip())
                self.cache_hook.add_partial(
                    "generate_until", (ctx[idx], gen_kwargs), answer
                )
                pbar.update(1)

        pbar.close()
        return re_ords.get_original(results)

    def _infer_one(
        self,
        raw_messages: list,
        gen_kwargs: dict,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        """Run one VLM inference request.

        Extracts the text prompt and PIL image from lmms_eval messages, then
        delegates to engine.generate() which uses AutoProcessor(text, images)
        together — ensuring input_ids and image_grid_thw are CONSISTENT (same
        number of image tokens in both).  Calling apply_chat_template separately
        from image preprocessing would produce mismatched token counts and break
        M-RoPE position ID computation.
        """
        # Extract PIL image (first local/PIL image) and text from messages
        image_path = None
        text_parts: list[str] = []

        for msg in raw_messages:
            content_raw = msg.get("content", []) if isinstance(msg, dict) \
                          else getattr(msg, "content", [])
            for item in content_raw:
                item_type = item.get("type") if isinstance(item, dict) \
                            else getattr(item, "type", None)
                if item_type == "image" and image_path is None:
                    img_val = (item.get("image") or item.get("url")) if isinstance(item, dict) \
                              else (getattr(item, "image", None) or getattr(item, "url", None))
                    if img_val is not None:
                        if hasattr(img_val, "convert"):
                            image_path = img_val          # PIL.Image — pass directly
                        elif isinstance(img_val, str) and not img_val.startswith("http"):
                            image_path = img_val           # local file path
                elif item_type == "text":
                    text_val = item.get("text", "") if isinstance(item, dict) \
                               else getattr(item, "text", "")
                    if text_val:
                        text_parts.append(text_val)

        prompt_text = " ".join(text_parts)

        # engine.generate() calls PromptFormatter → apply_chat_template(text+image marker)
        # then ImagePreprocessor → AutoProcessor(text=formatted, images=[image])
        # This ensures input_ids expansion and image_grid_thw come from the same call,
        # keeping M-RoPE position IDs consistent with the actual token sequence.
        answer = self.engine.generate(
            prompt=prompt_text,
            image_path=image_path,
            max_new_tokens=max_new_tokens,
            temperature=temperature if temperature > 0 else None,
        )

        until = gen_kwargs.get("until", [])
        if isinstance(until, str):
            until = [until]
        for stop in until:
            if stop and stop in answer:
                answer = answer.split(stop)[0]
        return answer.strip()

    def loglikelihood(self, requests):
        raise NotImplementedError(
            "OnnxVLMEval does not support loglikelihood. Use generate_until tasks."
        )

    def generate_until_multi_round(self, requests):
        raise NotImplementedError(
            "OnnxVLMEval does not support multi-round generation."
        )
