"""
Autoregressive generation loop for the lmms-eval ONNX VLM backend.

Provides:
   - merge_visual_embeddings(): replace image-placeholder tokens with vision features
   - greedy_generate(): prefill + decode loop with KV-cache

All functions are pure NumPy — no PyTorch dependency.

Architecture-specific utilities (e.g. M-RoPE position IDs for Qwen3-VL) live in
``ti_vlm_benchmark/processors/``.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

from ti_vlm_benchmark.backends.onnx_session import OnnxModelSessions


def merge_visual_embeddings(
    input_ids: np.ndarray,
    text_embeds: np.ndarray,
    image_features: np.ndarray,
    image_token_id: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Replace image-placeholder token embeddings with vision encoder features.

    Handles two cases:

    * **Single placeholder** (1 ``<|image_pad|>`` token → N vision features):
      The chat template inserts exactly one placeholder; we expand it to N
      positions by inserting the remaining N-1 features after it.

    * **Multiple pad tokens** (N ``<|image_pad|>`` tokens → N vision features):
      Direct 1-to-1 replacement of the contiguous run.

    Parameters
    ----------
    input_ids : int64 [1, seq_len]
        Token IDs from the tokenizer (may contain one or more image_token_id).
    text_embeds : float32 [1, seq_len, hidden_size]
        Token embeddings from the embedding ONNX model.
    image_features : float32 [num_patches, vision_hidden_size]
        Output of the vision encoder.  ``vision_hidden_size`` must equal
        ``hidden_size`` (the projection is assumed to be inside the vision
        encoder ONNX model).
    image_token_id : int
        Token ID of the image placeholder (e.g. 151655 for Qwen3-VL).

    Returns
    -------
    merged_embeds : float32 [1, new_seq_len, hidden_size]
    new_input_ids : int64  [1, new_seq_len]
        Updated input_ids with the placeholder(s) expanded to num_patches
        copies of image_token_id (used downstream for position ID computation).
    """
    ids_flat = input_ids[0]  # [seq_len]
    image_positions = np.where(ids_flat == image_token_id)[0]

    num_image_tokens = image_features.shape[0]

    # Ensure image_features is 3-D: [1, num_patches, hidden_size]
    if image_features.ndim == 2:
        image_features = image_features[np.newaxis, :]  # [1, num_patches, hidden]

    if len(image_positions) == 0:
        logger.warning(
            "No image placeholder token found in input_ids — "
            "prepending image features to the sequence."
        )
        merged = np.concatenate([image_features, text_embeds], axis=1)
        pad_ids = np.full((1, num_image_tokens), image_token_id, dtype=np.int64)
        new_ids = np.concatenate([pad_ids, input_ids], axis=1)
        return merged, new_ids

    if len(image_positions) > 1:
        # Multiple consecutive pad tokens (Qwen3-VL after processor expansion)
        first_pos = int(image_positions[0])
        last_pos = int(image_positions[-1])
        before = text_embeds[:, :first_pos, :]
        after = text_embeds[:, last_pos + 1:, :]
        merged = np.concatenate([before, image_features, after], axis=1)

        before_ids = input_ids[:, :first_pos]
        pad_ids = np.full((1, num_image_tokens), image_token_id, dtype=np.int64)
        after_ids = input_ids[:, last_pos + 1:]
        new_ids = np.concatenate([before_ids, pad_ids, after_ids], axis=1)
    else:
        # Single placeholder token — expand to num_patches positions
        pos = int(image_positions[0])
        before = text_embeds[:, :pos, :]
        after = text_embeds[:, pos + 1:, :]
        merged = np.concatenate([before, image_features, after], axis=1)

        before_ids = input_ids[:, :pos]
        pad_ids = np.full((1, num_image_tokens), image_token_id, dtype=np.int64)
        after_ids = input_ids[:, pos + 1:]
        new_ids = np.concatenate([before_ids, pad_ids, after_ids], axis=1)

    logger.debug(
        f"merge_visual_embeddings: seq {input_ids.shape[1]} → {merged.shape[1]} "
        f"({num_image_tokens} image tokens inserted)"
    )
    return merged, new_ids



def _sample_next_token(
    logits: np.ndarray,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float = 1.0,
    min_p: float = 0.0,
    generated_tokens: Optional[List[int]] = None,
) -> int:
    """Sample (or greedily select) the next token from logits [vocab_size]."""
    # Apply repetition penalty (if tokens have been generated)
    if repetition_penalty != 1.0 and generated_tokens:
        token_counts = {}
        for t in generated_tokens:
            token_counts[t] = token_counts.get(t, 0) + 1
        for token, count in token_counts.items():
            penalty = repetition_penalty ** count  # scale by frequency
            if logits[token] < 0:
                logits[token] *= penalty
            else:
                logits[token] /= penalty

    # Apply min-p filtering BEFORE temperature check
    if min_p > 0.0 and len(logits) > 0:
        max_prob = np.max(logits)
        threshold = min_p * max_prob
        logits = np.where(logits >= threshold, logits, -np.inf)

    if temperature == 0.0:
        return int(np.argmax(logits))

    logits = logits.astype(np.float64) / max(temperature, 1e-8)

    # Top-k filtering
    if 0 < top_k < len(logits):
        kth = np.partition(logits, -top_k)[-top_k]
        logits = np.where(logits >= kth, logits, -np.inf)

    # Softmax
    logits -= np.max(logits)
    probs = np.exp(logits)
    probs /= probs.sum()

    # Sort descending for top-p and min-p
    sorted_idx = np.argsort(probs)[::-1]
    sorted_logits = probs[sorted_idx]
    # Mask -inf entries before softmax
    valid_mask = sorted_logits > -np.inf
    if not valid_mask.any():
        return int(np.argmax(logits))  # fallback: all filtered, pick best

    probs[valid_mask] = np.exp(sorted_logits[valid_mask].astype(np.float64))
    probs[valid_mask] /= np.sum(probs[valid_mask])

    # Top-p (nucleus) filtering
    if top_p < 1.0:
        cumsum = np.cumsum(probs[sorted_idx])
        cutoff = int(np.searchsorted(cumsum, top_p)) + 1
        cutoff = min(cutoff, len(probs))
        probs[sorted_idx[cutoff:]] = 0.0

    # Min-p filtering
    if min_p > 0.0 and probs[0] > 0:
        threshold = min_p * probs[0]
        probs = np.where(probs >= threshold, probs, 0.0)

    # Renormalise and sample
    total = probs.sum()
    if total <= 0:
        # All filtered — fall back to greedy
        return int(sorted_idx[0])

    probs = probs / total
    chosen_rank = np.random.choice(len(probs), p=probs)
    return int(sorted_idx[chosen_rank])


def greedy_generate(
     sessions: OnnxModelSessions,
     inputs_embeds: np.ndarray,
     attention_mask: np.ndarray,
     position_ids: np.ndarray,
     eos_token_ids: List[int],
     max_new_tokens: int = 512,
     temperature: float = 0.0,
     top_p: float = 1.0,
     top_k: int = 0,
     stop_strings: Optional[List[str]] = None,
     tokenizer=None,
     repetition_penalty: float = 1.0,
     min_p: float = 0.0,
     initial_decode_pos: Optional[int] = None,
  ) -> List[int]:
    """Autoregressive generation with KV-cache.

    Parameters
    ----------
    sessions : OnnxModelSessions
        Loaded ONNX sessions (embedding + decoder required).
    inputs_embeds : float32 [1, seq_len, hidden_size]
        Merged embeddings (text + visual) for the prefill step.
    attention_mask : int64 [1, seq_len]
        Attention mask for the prefill step (all ones).
    position_ids : int64 [1, 3, seq_len] or [3, 1, seq_len]
        M-RoPE position IDs for the prefill step.
    eos_token_ids : list[int]
        Token IDs that signal end-of-sequence.
    max_new_tokens : int
        Maximum number of tokens to generate.
    temperature : float
        Sampling temperature.  0.0 = greedy (default, matches HF backend).
    top_p : float
        Nucleus sampling probability threshold.
    top_k : int
        Top-k sampling.  0 = disabled.
    stop_strings : list[str], optional
        Additional stop sequences (e.g. ``["\\n\\n"]`` for MME tasks).
        Generation stops when any stop string appears in the decoded output.
    tokenizer : optional
        Tokenizer used to decode partial output for stop-string checking.
        Required when ``stop_strings`` is non-empty.

    Returns
    -------
    list[int]
        Generated token IDs (not including the input prompt).
    """
    eos_set = set(eos_token_ids)
    active_stop_strings = [s for s in (stop_strings or []) if s]
    generated: List[int] = []

    # Initialise empty KV-cache for prefill
    past_kvs: Dict[str, np.ndarray] = sessions.init_empty_kv_cache()

    # ── Prefill ──────────────────────────────────────────────────────────────
    decoder_inputs: Dict[str, np.ndarray] = {
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        **past_kvs,
    }

    outputs = sessions.decoder_session.run(None, decoder_inputs)
    logits = outputs[0]  # [1, seq_len, vocab_size]
    past_kvs = sessions.extract_kv_cache(outputs)

    # For M-RoPE, after-image text positions use a grid offset so the last
    # prefill text position < seq_len - 1. Use initial_decode_pos when provided
    # so the decode loop continues from the correct position, not from past_len.
    decode_pos = initial_decode_pos if initial_decode_pos is not None else inputs_embeds.shape[1]

    def _check_stop_strings(toks: List[int]) -> bool:
        """Return True if any stop string appears in the decoded output."""
        if not active_stop_strings or tokenizer is None:
            return False
        partial = tokenizer.decode(toks, skip_special_tokens=True)
        return any(s in partial for s in active_stop_strings)

    # Sample first token from last position of prefill logits
    next_token = _sample_next_token(
        logits[0, -1, :],
        temperature,
        top_p,
        top_k,
        repetition_penalty=repetition_penalty,
        min_p=min_p,
        generated_tokens=generated
    )
    generated.append(next_token)
    if next_token in eos_set or _check_stop_strings(generated):
        return generated

    # ── Decode loop ──────────────────────────────────────────────────────────
    for _ in range(1, max_new_tokens):
        # Embed the last generated token
        token_ids = np.array([[next_token]], dtype=np.int64)
        next_embeds = sessions.embedding_session.run(None, {"input_ids": token_ids})[0]
        # next_embeds: [1, 1, hidden_size]

        # Update attention mask: length = actual KV cache size + 1
        past_len = past_kvs[
            sessions.kv_input_key_pattern.replace("{i}", "0")
        ].shape[2]
        new_mask = np.ones((1, past_len + 1), dtype=np.int64)

        # Use decode_pos counter for position IDs (not past_len).
        # M-RoPE offsets text-after-image positions by max(H_grid, W_grid),
        # so past_len != last M-RoPE text position; decode_pos tracks the
        # correct continuation.
        if sessions.position_ids_shape == "sections_first_3d":
            next_pos = np.full((3, 1, 1), decode_pos, dtype=np.int64)
        elif sessions.position_ids_shape == "batch_first_3d":
            next_pos = np.full((1, 3, 1), decode_pos, dtype=np.int64)
        elif sessions.position_ids_shape == "2d":
            next_pos = np.array([[decode_pos]], dtype=np.int64)
        else:
            next_pos = None  # decoder does not take position_ids
        decode_pos += 1

        decoder_inputs = {
            "inputs_embeds": next_embeds,
            "attention_mask": new_mask,
            **past_kvs,
        }
        if next_pos is not None:
            decoder_inputs["position_ids"] = next_pos

        outputs = sessions.decoder_session.run(None, decoder_inputs)
        logits = outputs[0]  # [1, 1, vocab_size]
        past_kvs = sessions.extract_kv_cache(outputs)

        next_token = _sample_next_token(
            logits[0, -1, :],
            temperature,
            top_p,
            top_k,
            repetition_penalty=repetition_penalty,
            min_p=min_p,
            generated_tokens=generated
        )
        generated.append(next_token)
        if next_token in eos_set or _check_stop_strings(generated):
            break

    logger.debug(f"greedy_generate: produced {len(generated)} tokens")
    return generated
