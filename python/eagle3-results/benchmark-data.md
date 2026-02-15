# EAGLE-3 Benchmark Data

Platform: M3 Ultra 96GB (Mac Studio)
Date: 2026-02-14
Target model: mlx-community/Meta-Llama-3.1-8B-Instruct-4bit
EAGLE head: yuhuili/EAGLE3-LLaMA3.1-Instruct-8B (converted to MLX)
Generation length: 128 tokens per prompt
Warmup: 2 runs before measurement
Prompts: 5 (see eagle_bench.py PROMPTS list)

## Primary Results (128 tokens)

| Configuration | EAGLE tok/s | Baseline tok/s | Speedup | Acceptance Rate |
|---|---|---|---|---|
| 4-bit draft + skip_step2c + single eval | 118.9 | 113.7 | 1.05x | 0.34 |
| 4-bit draft + step2c (no skip) | 113.6 | 109.9 | 1.03x | 0.34 |
| fp16 draft + step2c | 106.2 | 112.6 | 0.94x | 0.34 |
| 8-bit draft + step2c | 111.7 | 112.3 | 1.00x | 0.34 |

## Extended Generation (256 tokens)

| Configuration | EAGLE tok/s | Baseline tok/s | Speedup |
|---|---|---|---|
| 4-bit + skip_step2c | 109.1 | 112.9 | 0.97x |

Note: At 256 tokens, RoPE drift from skip_step2c reaches ~48 positions.
Acceptance rate drops to 0.23 at this length (with or without step2c).
The speedup degrades because the acceptance rate naturally decreases for
longer generations as the model enters less predictable territory.

## Optimization Progression

Starting from naive implementation → best configuration:

| Step | Change | Speedup | Delta |
|---|---|---|---|
| 0 | Naive (fp16 draft, 3x mx.eval, with step2c) | 0.94x | baseline |
| 1 | + 4-bit draft quantization | 1.00x | +0.06x |
| 2 | + skip step2c (RoPE offset compensation) | 1.03x | +0.03x |
| 3 | + single mx.eval (no intermediate syncs) | 1.05x | +0.02x |

## Timing Breakdown (Per Generation Step)

Approximate per-step timing at best configuration:

| Component | Time |
|---|---|
| Baseline token (target model forward) | ~8.8ms |
| Draft head forward (4-bit) | ~0.4ms |
| Extra verification token | ~1.0ms |
| GPU sync overhead | ~0.5ms |
| **Total EAGLE overhead** | **~1.9ms** |
| Tokens saved (0.34 x 8.8ms) | ~3.0ms |
| **Net saving per step** | **~1.1ms** |

## Acceptance Rate Observations

- Acceptance rate with quantized (4-bit) draft: 0.34
- Acceptance rate with fp16 draft: 0.34
- Acceptance rate with 8-bit draft: 0.34
- Quantization has zero effect on acceptance rate

- num_draft=1, position 1 accuracy: ~34%
- num_draft=2, position 2 accuracy: ~10% (autoregressive accuracy collapse)
- num_draft > 1 is not beneficial due to this accuracy drop

## RoPE Drift from skip_step2c

The skip_step2c optimization lets the draft KV cache fall behind the target
cache. The drift (measured in positions) accumulates over the generation:

| Tokens generated | Approximate drift | Acceptance rate |
|---|---|---|
| 32 | ~8 | 0.34 |
| 64 | ~16 | 0.32 |
| 128 | ~32 | 0.30 |
| 256 | ~48 | 0.23 |

Acceptance rate with step2c enabled (no drift) at 256 tokens: also 0.23.
The degradation is from generation length, not from RoPE drift.

## Reproduction Commands

```bash
# Best configuration (matches 1.05x result)
python eagle_bench.py \
    --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
    --eagle-model eagle3-mlx \
    --quantize-draft 4 \
    --warmup 2

# Standard loop (matches 1.03x result)
python eagle_bench.py \
    --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
    --eagle-model eagle3-mlx \
    --quantize-draft 4 \
    --no-skip-step2c \
    --warmup 2

# FP16 draft (matches 0.94x result)
python eagle_bench.py \
    --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
    --eagle-model eagle3-mlx \
    --warmup 2
```
