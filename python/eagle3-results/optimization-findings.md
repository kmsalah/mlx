# EAGLE-3 MLX Optimization Findings

Date: 2026-02-14

## Best Configuration: 1.05x speedup over baseline
- **4-bit quantized draft model** (nn.quantize, bits=4)
- **skip_step2c** (RoPE offset compensation via extra_offset parameter)
- **Single mx.eval** per generation step (combined target + draft cache eval)
- **num_draft=1** (deeper drafting hurts due to autoregressive accuracy decay)

## What Worked
1. **Draft model quantization (4-bit)**: Cuts draft forward pass from ~0.9ms to ~0.4ms.
   Acceptance rate UNCHANGED (0.34 with/without quantization). Pure win.
2. **Skip step 2c**: Eliminates 1 draft forward pass per step (~0.4ms with 4-bit).
   Acceptance drops very slightly (0.34→0.32 at 128 tokens). Net positive.
3. **Combined mx.eval**: Reduces 3 GPU sync points to 1. Saves ~0.5ms per step.

## What Didn't Work
1. **skip_step2c without quantization**: The draft overhead still too high to overcome
2. **8-bit quantization**: Less benefit than 4-bit (weight loading still too large)
3. **num_draft > 1**: Autoregressive accuracy drops to ~10% for position 2+
4. **Sync-free loop alone (no quantization)**: Marginal benefit, can't overcome draft overhead

## Key Architectural Insight
On Apple Silicon with 4-bit target model, the per-token activation cost is ~0.5-1ms.
This makes tree verification with many candidates expensive (unlike CUDA where N tokens
cost ~same as 1 token). Optimal strategy is small num_draft with minimal draft overhead.

## RoPE Drift from skip_step2c
- Drift accumulates: +1 per accepted token (never resets)
- At 256 tokens: drift ~48, acceptance 0.23 (same as with step2c!)
- The draft model's fused_features (target hidden states) compensate for missing attention entries
- Text output always matches baseline (target model verifies everything)

## Benchmark Results (M3 Ultra 96GB, LLaMA-3.1-8B-Instruct 4-bit)

| Config | EAGLE tok/s | Baseline tok/s | Speedup |
|--------|-------------|----------------|---------|
| 4-bit draft + skip_step2c | 118.9 | 113.7 | 1.05x |
| 4-bit draft + step2c | 113.6 | 109.9 | 1.03x |
| fp16 draft + step2c | 106.2 | 112.6 | 0.94x |
| 8-bit draft + step2c | 111.7 | 112.3 | 1.00x |

## Files on Mac Studio
- ~/mlx/python/eagle_draft.py (with extra_offset support)
- ~/mlx/python/eagle_generate.py (optimized loop)
- ~/mlx/python/eagle_bench.py (benchmark harness)
- ~/mlx/python/eagle_convert.py (weight converter)
- ~/eagle3-mlx/ (converted weights)

## Future Optimizations
- **Tree attention with custom position IDs**: Could give 1.3-1.5x but requires
  modifying the target model's forward pass (custom RoPE per depth level)
- **Batched candidate verification**: Process K candidates at same position via
  batch dimension (B=K). Avoids tree mask complexity.
- **Periodic draft cache rebasing**: Process accumulated skipped positions in batch
  every N steps to prevent drift accumulation for very long generations.
