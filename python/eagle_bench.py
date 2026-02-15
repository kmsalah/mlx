"""EAGLE-3 Benchmark: Compare baseline vs EAGLE speculative decoding.

Runs multiple prompts through both baseline and EAGLE generation,
reports per-prompt and aggregate statistics.

Usage:
    python eagle_bench.py \
        --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
        --eagle-model eagle3-mlx \
        --max-tokens 128
"""

import argparse
import time

import mlx.core as mx
import mlx.nn as nn


PROMPTS = [
    "Explain quantum entanglement in simple terms.",
    "Write a Python function to compute the nth Fibonacci number efficiently.",
    "What are the main differences between TCP and UDP?",
    "The theory of general relativity states that",
    "In machine learning, gradient descent works by",
]


def main():
    parser = argparse.ArgumentParser(description="EAGLE-3 Benchmark")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--eagle-model", type=str, required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--num-draft", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1,
                        help="Number of warmup runs before benchmarking")
    parser.add_argument("--quantize-draft", type=int, default=0,
                        help="Quantize draft model to N bits (0=no, 4 or 8)")
    parser.add_argument("--no-skip-step2c", action="store_true",
                        help="Don't skip step 2c")
    args = parser.parse_args()

    from mlx_lm import load as mlx_load
    from eagle_generate import (
        eagle_generate, baseline_generate, load_eagle_model,
    )

    print(f"Loading target model: {args.model}")
    model, tokenizer = mlx_load(args.model)

    print(f"Loading EAGLE-3 head: {args.eagle_model}")
    draft_model, eagle_config, d2t, t2d = load_eagle_model(args.eagle_model)

    if args.quantize_draft > 0:
        print(f"Quantizing draft model to {args.quantize_draft}-bit...")
        nn.quantize(draft_model, bits=args.quantize_draft)
        mx.eval(draft_model.parameters())

    capture_layers = eagle_config.hidden_state_layers
    skip_step2c = not args.no_skip_step2c

    print(f"Options: num_draft={args.num_draft}, "
          f"quantize={args.quantize_draft or 'no'}, "
          f"skip_step2c={skip_step2c}")

    # Warmup
    for i in range(args.warmup):
        print(f"Warmup {i+1}/{args.warmup}...")
        baseline_generate(model, tokenizer, "Hello", max_tokens=16)
        eagle_generate(model, draft_model, tokenizer, "Hello",
                       d2t, t2d, max_tokens=16,
                       capture_layers=capture_layers, num_draft=args.num_draft,
                       skip_step2c=skip_step2c)

    print(f"\n{'='*70}")
    print(f"{'Prompt':<55} {'Baseline':>8} {'EAGLE':>8} {'Speedup':>8}")
    print(f"{'':55} {'tok/s':>8} {'tok/s':>8} {'':>8}")
    print(f"{'='*70}")

    total_baseline_tps = 0
    total_eagle_tps = 0
    total_accept_rate = 0

    for prompt in PROMPTS:
        # Baseline
        _, baseline_tps = baseline_generate(
            model, tokenizer, prompt, max_tokens=args.max_tokens
        )
        mx.metal.reset_peak_memory()

        # EAGLE
        _, stats = eagle_generate(
            model, draft_model, tokenizer, prompt,
            d2t, t2d,
            max_tokens=args.max_tokens,
            capture_layers=capture_layers,
            num_draft=args.num_draft,
            skip_step2c=skip_step2c,
        )
        mx.metal.reset_peak_memory()

        speedup = stats.tokens_per_sec / max(baseline_tps, 0.01)
        short_prompt = prompt[:52] + "..." if len(prompt) > 55 else prompt

        print(f"{short_prompt:<55} {baseline_tps:>7.1f} {stats.tokens_per_sec:>7.1f} {speedup:>7.2f}x")

        total_baseline_tps += baseline_tps
        total_eagle_tps += stats.tokens_per_sec
        total_accept_rate += stats.acceptance_rate

    n = len(PROMPTS)
    avg_baseline = total_baseline_tps / n
    avg_eagle = total_eagle_tps / n
    avg_accept = total_accept_rate / n
    avg_speedup = avg_eagle / max(avg_baseline, 0.01)

    print(f"{'='*70}")
    print(f"{'Average':<55} {avg_baseline:>7.1f} {avg_eagle:>7.1f} {avg_speedup:>7.2f}x")
    print(f"\nAverage acceptance rate: {avg_accept:.2f} tokens/step")
    print(f"Draft tokens per step: {args.num_draft}")


if __name__ == "__main__":
    main()
