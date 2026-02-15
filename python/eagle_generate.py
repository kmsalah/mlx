"""EAGLE-3 Speculative Decoding for MLX.

Self-contained EAGLE-3 inference loop that works with any mlx-lm Llama model.
Uses a modified forward pass to capture hidden states from specific layers,
then feeds them to the EAGLE-3 draft head for speculative token prediction.

This prototype uses greedy single-path drafting (no tree attention) for
simplicity. Still faster than standard generation because the draft head
is much cheaper than a full forward pass.

Usage:
    python eagle_generate.py \
        --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
        --eagle-model eagle3-mlx \
        --prompt "The capital of France is"
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from eagle_draft import EAGLEConfig, EAGLEDraftModel


# ---------------------------------------------------------------------------
# Modified forward pass to capture hidden states
# ---------------------------------------------------------------------------

def forward_with_hidden_states(
    model,
    inputs: mx.array,
    cache=None,
    capture_layers: Tuple[int, ...] = (2, 16, 29),
) -> Tuple[mx.array, mx.array, List[mx.array]]:
    """Run the model forward pass while capturing hidden states from specific layers.

    Captures **pre-layer** activations (the hidden state BEFORE each specified
    layer processes it), matching the EAGLE-3 training convention.

    Works with any mlx-lm model that has:
      - model.model.embed_tokens
      - model.model.layers
      - model.model.norm
      - model.lm_head (or model.model.embed_tokens.as_linear for tied weights)

    Args:
        model: The mlx-lm model (e.g., from mlx_lm.load)
        inputs: Token IDs [B, L]
        cache: KV cache list
        capture_layers: Which layer indices to capture pre-layer hidden states from

    Returns:
        logits: [B, L, vocab_size]
        embed: Token embeddings [B, L, hidden_size]
        hidden_states: List of pre-layer hidden state tensors, one per capture_layer
    """
    inner = model.model  # LlamaModel
    h = inner.embed_tokens(inputs)
    embed = h  # Save embeddings for the draft head

    if cache is None:
        cache = [None] * len(inner.layers)

    # Build attention mask
    from mlx_lm.models.base import create_attention_mask

    # fa_idx/swa_idx were added in recent mlx-lm; fall back to index 0
    fa_idx = getattr(inner, 'fa_idx', 0)
    swa_idx = getattr(inner, 'swa_idx', None)
    sliding_window = getattr(inner, 'sliding_window', None)

    fa_mask = create_attention_mask(h, cache[fa_idx])

    swa_mask = None
    if swa_idx is not None:
        swa_mask = create_attention_mask(
            h, cache[swa_idx], window_size=sliding_window
        )

    captured = {}
    for i, (layer, c) in enumerate(zip(inner.layers, cache)):
        # Capture BEFORE the layer executes (pre-layer activation)
        if i in capture_layers:
            captured[i] = h
        mask = swa_mask if getattr(layer, 'use_sliding', False) else fa_mask
        h = layer(h, mask, cache=c)

    h = inner.norm(h)

    # Compute logits
    # Models with tie_word_embeddings=True use embed_tokens.as_linear
    # Models with separate lm_head have it as an attribute
    if hasattr(model, 'lm_head') and model.lm_head is not None:
        logits = model.lm_head(h)
    else:
        logits = inner.embed_tokens.as_linear(h)

    # Return hidden states in order
    hidden_states = [captured[i] for i in capture_layers]

    return logits, embed, hidden_states


# ---------------------------------------------------------------------------
# EAGLE-3 model loading
# ---------------------------------------------------------------------------

def load_eagle_model(eagle_dir: str, config_overrides: Dict = None) -> Tuple[EAGLEDraftModel, EAGLEConfig, mx.array, mx.array]:
    """Load a converted EAGLE-3 draft model.

    Args:
        eagle_dir: Path to directory with weights.safetensors and config.json
        config_overrides: Optional config overrides

    Returns:
        draft_model: EAGLEDraftModel
        config: EAGLEConfig
        d2t: draft-to-target vocab mapping [draft_vocab_size]
        t2d: target-to-draft vocab mask [target_vocab_size]
    """
    eagle_path = Path(eagle_dir)

    # Load config
    with open(eagle_path / "config.json") as f:
        cfg = json.load(f)
    if config_overrides:
        cfg.update(config_overrides)

    config = EAGLEConfig(
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"],
        num_attention_heads=cfg["num_attention_heads"],
        num_key_value_heads=cfg["num_key_value_heads"],
        draft_vocab_size=cfg["draft_vocab_size"],
        target_vocab_size=cfg["target_vocab_size"],
        rms_norm_eps=cfg.get("rms_norm_eps", 1e-5),
        rope_theta=cfg.get("rope_theta", 500000.0),
        hidden_state_layers=tuple(cfg.get("hidden_state_layers", [2, 16, 29])),
    )

    # Create model and load weights
    draft_model = EAGLEDraftModel(config)
    weights = mx.load(str(eagle_path / "weights.safetensors"))

    # Separate vocab mapping from model weights
    d2t = weights.pop("d2t")
    t2d = weights.pop("t2d")

    # Load model weights
    draft_model.load_weights(list(weights.items()))
    mx.eval(draft_model.parameters())

    return draft_model, config, d2t, t2d


# ---------------------------------------------------------------------------
# EAGLE-3 generation loop
# ---------------------------------------------------------------------------

@dataclass
class EAGLEStats:
    """Statistics from EAGLE generation."""
    total_tokens: int = 0
    accepted_tokens: int = 0
    draft_steps: int = 0
    total_time: float = 0.0
    prefill_time: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted_tokens / max(self.draft_steps, 1)

    @property
    def tokens_per_sec(self) -> float:
        gen_time = self.total_time - self.prefill_time
        return self.total_tokens / max(gen_time, 1e-9)


def _create_causal_mask(L: int) -> mx.array:
    """Create a causal attention mask [1, 1, L, L] for draft model prefill."""
    row = mx.arange(L)
    col = mx.arange(L)
    # mask[i,j] = 0 if j <= i (attend), large negative if j > i (masked)
    # Use float16 to match model dtype (SDPA requires mask promotable to output type)
    mask = (col[None, :] > row[:, None]).astype(mx.float16) * mx.array(-1e4, dtype=mx.float16)
    return mask.reshape(1, 1, L, L)


def eagle_generate(
    model,
    draft_model: EAGLEDraftModel,
    tokenizer,
    prompt: str,
    d2t: mx.array,
    t2d: mx.array,
    max_tokens: int = 128,
    capture_layers: Tuple[int, ...] = (2, 16, 29),
    num_draft: int = 1,
    skip_step2c: bool = True,
) -> Tuple[str, EAGLEStats]:
    """Generate text using EAGLE-3 speculative decoding.

    Optimized EAGLE with:
      - Sync-free inner loop (single mx.eval per step)
      - Optional step-2c elimination with RoPE offset compensation
      - Supports quantized draft model

    The loop:
      1. Prefill: run target + draft model on prompt, build both KV caches
      2. Draft: run EAGLE head to predict next tokens greedily (all lazy)
      3. Verify: run target model on draft tokens (lazy)
      4. Single sync, then accept/reject and trim caches
      5. Repeat

    Args:
        model: Target mlx-lm model
        draft_model: EAGLE-3 draft head
        tokenizer: Tokenizer (from mlx_lm.load)
        prompt: Input prompt string
        d2t: Draft-to-target vocabulary mapping
        t2d: Target-to-draft vocabulary mask
        max_tokens: Maximum tokens to generate
        capture_layers: Which target model layers to capture
        num_draft: Number of draft tokens per step (1 recommended)
        skip_step2c: Skip the cache-completeness draft call (saves ~0.9ms/step)

    Returns:
        generated_text: The generated text
        stats: Generation statistics
    """
    from mlx_lm.models import cache as cache_module

    stats = EAGLEStats()
    t_start = time.perf_counter()

    # Tokenize prompt
    tokens = tokenizer.encode(prompt)
    input_ids = mx.array(tokens)[None]  # [1, seq_len]

    # Create target model KV cache
    target_cache = cache_module.make_prompt_cache(model)

    # ---- Step 1a: Prefill target model ----
    logits, embed, hidden_states = forward_with_hidden_states(
        model, input_ids, cache=target_cache, capture_layers=capture_layers,
    )
    mx.eval(logits, embed, *hidden_states)
    mx.eval([c.state for c in target_cache])

    # ---- Step 1b: Prefill draft model (build its KV cache with prompt context) ----
    L = input_ids.shape[1]
    causal_mask = _create_causal_mask(L) if L > 1 else None
    _, draft_cache, _ = draft_model(
        embed, hidden_states, mask=causal_mask, cache=None,
    )
    mx.eval(draft_cache)

    stats.prefill_time = time.perf_counter() - t_start

    # Get first token from target model
    next_token = mx.argmax(logits[:, -1:, :], axis=-1)  # [1, 1]
    mx.eval(next_token)
    generated = [next_token.item()]

    # Target hidden states at last prompt position (for the first bridge token)
    last_hidden = [h[:, -1:, :] for h in hidden_states]

    eos_token_ids = set()
    if hasattr(tokenizer, 'eos_token_id') and tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, list):
            eos_token_ids = set(tokenizer.eos_token_id)
        else:
            eos_token_ids = {tokenizer.eos_token_id}

    # skip_step2c only supported for num_draft=1 (multi-draft cache alignment is complex)
    if num_draft > 1:
        skip_step2c = False

    # RoPE offset drift tracker (for skip_step2c mode)
    # Drift = how many positions the draft cache is behind the target cache.
    # Grows by 1 for each accepted token (not processed through draft model).
    # Never resets — accumulates over the entire generation.
    rope_drift = 0

    # ---- Generation loop ----
    while len(generated) < max_tokens:
        if generated[-1] in eos_token_ids:
            break

        # ---- Step 2: Draft tokens (all lazy — no sync until verification) ----
        # 2a: Bridge token with target hidden states
        bridge_embed = model.model.embed_tokens(mx.array([[generated[-1]]]))
        draft_logits, draft_cache, draft_h = draft_model(
            bridge_embed, last_hidden, cache=draft_cache,
            extra_offset=rope_drift,
        )

        # Draft prediction as mx.array (NO .item() — stays lazy)
        d_vocab_arr = mx.argmax(draft_logits[:, -1:, :], axis=-1)  # [1, 1] int32
        d_vocab_scalar = d_vocab_arr.reshape(-1)  # [1]
        d_target_arr = d_vocab_scalar + d2t[d_vocab_scalar]  # [1] target token ID

        if num_draft == 1:
            # Fast path: single draft token, no autoregressive loop
            if not skip_step2c:
                # Step 2c: extend draft cache with the draft token
                step2c_embed = model.model.embed_tokens(d_target_arr.reshape(1, 1))
                _, draft_cache, _ = draft_model(
                    step2c_embed, draft_h[:, -1:, :], cache=draft_cache,
                    extra_offset=rope_drift,
                )

            # Build verify input: [last_accepted, draft_token]
            verify_input = mx.concatenate([
                mx.array([[generated[-1]]]),
                d_target_arr.reshape(1, 1),
            ], axis=1)  # [1, 2]

            # ---- Step 3: Verify (lazy) ----
            verify_logits, _, verify_hidden = forward_with_hidden_states(
                model, verify_input, cache=target_cache,
                capture_layers=capture_layers,
            )

            # ---- Single sync point (one eval for everything) ----
            to_eval = [verify_logits, *verify_hidden, d_target_arr,
                        draft_cache[0], draft_cache[1]]
            for c in target_cache:
                if hasattr(c, 'keys') and c.keys is not None:
                    to_eval.extend([c.keys, c.values])
            mx.eval(*to_eval)

            # ---- Step 4: Accept/reject ----
            d_target_val = d_target_arr.item()
            target_preds = mx.argmax(verify_logits[0], axis=-1).tolist()

            if target_preds[0] == d_target_val:
                # Draft accepted + bonus token
                generated.append(d_target_val)
                generated.append(target_preds[1])
                n_accepted = 1
                stats.accepted_tokens += 1
            else:
                # Draft rejected — use target's prediction
                generated.append(target_preds[0])
                n_accepted = 0

            stats.draft_steps += 1
            stats.total_tokens = len(generated)

            # ---- Step 5: Trim caches ----
            n_to_trim = 1 - n_accepted
            if n_to_trim > 0:
                cache_module.trim_prompt_cache(target_cache, n_to_trim)
                if not skip_step2c:
                    k, v = draft_cache
                    draft_cache = (k[:, :, :-n_to_trim, :], v[:, :, :-n_to_trim, :])

            # Update RoPE drift for skip_step2c mode
            if skip_step2c and n_accepted > 0:
                rope_drift += n_accepted  # Draft cache fell behind by 1

            # Update hidden states for next bridge
            pos = n_accepted
            last_hidden = [h[:, pos:pos+1, :] for h in verify_hidden]

        else:
            # Multi-draft path: need .item() syncs for autoregressive loop
            mx.eval(d_target_arr, draft_cache)
            d_target_val = d_target_arr.item()
            draft_tokens = [d_target_val]
            cur_hidden = draft_h[:, -1:, :]

            # Generate remaining draft tokens autoregressively
            for _ in range(num_draft - 1):
                cur_embed = model.model.embed_tokens(mx.array([[draft_tokens[-1]]]))
                draft_logits, draft_cache, draft_h = draft_model(
                    cur_embed, cur_hidden, cache=draft_cache,
                    extra_offset=rope_drift,
                )
                d_vocab = mx.argmax(draft_logits[:, -1:, :], axis=-1).item()
                d_target = d_vocab + d2t[d_vocab].item()
                draft_tokens.append(d_target)
                cur_hidden = draft_h[:, -1:, :]

            # Step 2c: cache completeness
            if not skip_step2c:
                last_draft_embed = model.model.embed_tokens(
                    mx.array([[draft_tokens[-1]]])
                )
                _, draft_cache, _ = draft_model(
                    last_draft_embed, cur_hidden, cache=draft_cache,
                    extra_offset=rope_drift,
                )

            # Verify all draft tokens
            verify_input = mx.array([[generated[-1]] + draft_tokens])
            verify_logits, _, verify_hidden = forward_with_hidden_states(
                model, verify_input, cache=target_cache,
                capture_layers=capture_layers,
            )
            to_eval = [verify_logits, *verify_hidden,
                        draft_cache[0], draft_cache[1]]
            for c in target_cache:
                if hasattr(c, 'keys') and c.keys is not None:
                    to_eval.extend([c.keys, c.values])
            mx.eval(*to_eval)

            # Accept/reject
            n_accepted = 0
            target_preds = mx.argmax(verify_logits[0], axis=-1).tolist()
            for i in range(len(draft_tokens)):
                if target_preds[i] == draft_tokens[i]:
                    generated.append(draft_tokens[i])
                    n_accepted += 1
                    stats.accepted_tokens += 1
                else:
                    generated.append(target_preds[i])
                    break
            else:
                generated.append(target_preds[len(draft_tokens)])

            stats.draft_steps += 1
            stats.total_tokens = len(generated)

            # Trim caches
            n_to_trim = len(draft_tokens) - n_accepted
            if n_to_trim > 0:
                cache_module.trim_prompt_cache(target_cache, n_to_trim)
                if not skip_step2c:
                    k, v = draft_cache
                    draft_cache = (k[:, :, :-n_to_trim, :], v[:, :, :-n_to_trim, :])

            # rope_drift stays 0 for multi-draft (skip_step2c forced off)

            pos = n_accepted
            last_hidden = [h[:, pos:pos+1, :] for h in verify_hidden]

    stats.total_tokens = len(generated)
    stats.total_time = time.perf_counter() - t_start

    output_text = tokenizer.decode(generated)
    return output_text, stats


# ---------------------------------------------------------------------------
# Baseline generation for comparison
# ---------------------------------------------------------------------------

def baseline_generate(
    model,
    tokenizer,
    prompt: str,
    max_tokens: int = 128,
) -> Tuple[str, float]:
    """Standard autoregressive generation for baseline comparison.

    Returns:
        text: Generated text
        tokens_per_sec: Generation speed
    """
    from mlx_lm.models import cache as cache_module

    tokens = tokenizer.encode(prompt)
    input_ids = mx.array(tokens)[None]

    target_cache = cache_module.make_prompt_cache(model)

    t_start = time.perf_counter()

    # Prefill
    logits = model(input_ids, cache=target_cache)
    mx.eval(logits)
    mx.eval([c.state for c in target_cache])

    prefill_time = time.perf_counter() - t_start

    next_token = mx.argmax(logits[:, -1:, :], axis=-1)
    mx.eval(next_token)
    generated = [next_token.item()]

    eos_token_ids = set()
    if hasattr(tokenizer, 'eos_token_id') and tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, list):
            eos_token_ids = set(tokenizer.eos_token_id)
        else:
            eos_token_ids = {tokenizer.eos_token_id}

    # Autoregressive loop
    for _ in range(max_tokens - 1):
        if generated[-1] in eos_token_ids:
            break

        token_input = mx.array([[generated[-1]]])
        logits = model(token_input, cache=target_cache)
        mx.eval(logits)

        next_token = mx.argmax(logits[:, -1:, :], axis=-1)
        mx.eval(next_token)
        generated.append(next_token.item())

    total_time = time.perf_counter() - t_start
    gen_time = total_time - prefill_time
    tps = len(generated) / max(gen_time, 1e-9)

    return tokenizer.decode(generated), tps


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="EAGLE-3 Speculative Decoding for MLX")
    parser.add_argument("--model", type=str, required=True,
                        help="mlx-lm model path or HF repo")
    parser.add_argument("--eagle-model", type=str, required=True,
                        help="Path to converted EAGLE-3 weights directory")
    parser.add_argument("--prompt", type=str,
                        default="The meaning of life is",
                        help="Input prompt")
    parser.add_argument("--max-tokens", type=int, default=128,
                        help="Maximum tokens to generate")
    parser.add_argument("--num-draft", type=int, default=1,
                        help="Number of draft tokens per step (1 recommended)")
    parser.add_argument("--baseline", action="store_true",
                        help="Also run baseline generation for comparison")
    parser.add_argument("--quantize-draft", type=int, default=0,
                        help="Quantize draft model to N bits (0=no quantization, 4 or 8)")
    parser.add_argument("--no-skip-step2c", action="store_true",
                        help="Don't skip step 2c (cache completeness call)")

    args = parser.parse_args()

    # Import mlx_lm
    from mlx_lm import load as mlx_load

    print(f"Loading target model: {args.model}")
    model, tokenizer = mlx_load(args.model)

    print(f"Loading EAGLE-3 head: {args.eagle_model}")
    draft_model, eagle_config, d2t, t2d = load_eagle_model(args.eagle_model)

    # Quantize draft model if requested
    if args.quantize_draft > 0:
        print(f"Quantizing draft model to {args.quantize_draft}-bit...")
        nn.quantize(draft_model, bits=args.quantize_draft)
        mx.eval(draft_model.parameters())

    skip_step2c = not args.no_skip_step2c
    print(f"EAGLE config: hidden={eagle_config.hidden_size}, "
          f"draft_vocab={eagle_config.draft_vocab_size}, "
          f"layers={eagle_config.hidden_state_layers}")
    print(f"Options: num_draft={args.num_draft}, "
          f"quantize={args.quantize_draft or 'no'}, "
          f"skip_step2c={skip_step2c}")

    # EAGLE generation
    print(f"\n{'='*60}")
    print(f"EAGLE-3 Generation (num_draft={args.num_draft})")
    print(f"{'='*60}")
    print(f"Prompt: {args.prompt}\n")

    text, stats = eagle_generate(
        model, draft_model, tokenizer, args.prompt,
        d2t, t2d,
        max_tokens=args.max_tokens,
        capture_layers=eagle_config.hidden_state_layers,
        num_draft=args.num_draft,
        skip_step2c=skip_step2c,
    )

    print(f"Generated: {text}")
    print(f"\nStats:")
    print(f"  Total tokens: {stats.total_tokens}")
    print(f"  Draft steps: {stats.draft_steps}")
    print(f"  Accepted tokens: {stats.accepted_tokens}")
    print(f"  Acceptance rate: {stats.acceptance_rate:.2f}")
    print(f"  Prefill time: {stats.prefill_time:.3f}s")
    print(f"  Generation tok/s: {stats.tokens_per_sec:.1f}")

    # Baseline comparison
    if args.baseline:
        print(f"\n{'='*60}")
        print(f"Baseline Generation")
        print(f"{'='*60}")
        print(f"Prompt: {args.prompt}\n")

        baseline_text, baseline_tps = baseline_generate(
            model, tokenizer, args.prompt, max_tokens=args.max_tokens,
        )
        print(f"Generated: {baseline_text}")
        print(f"  Baseline tok/s: {baseline_tps:.1f}")
        print(f"\n  Speedup: {stats.tokens_per_sec / baseline_tps:.2f}x")


if __name__ == "__main__":
    main()
