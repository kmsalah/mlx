# EAGLE-3 Speculative Decoding on MLX

First implementation of EAGLE-3 ([Li et al., NeurIPS 2025](https://arxiv.org/abs/2503.01840)) on Apple Silicon / MLX.

**Discussion:** [ml-explore/mlx-lm #890](https://github.com/ml-explore/mlx-lm/discussions/890)

> **Note:** This implementation was produced via LLM prompting across multiple sessions.
> Not independently verified beyond the benchmark results below. Use at your own risk.

## Requirements

- macOS with Apple Silicon
- Python 3.10+
- `mlx` and `mlx-lm` (`pip install mlx mlx-lm`)
- `torch` (one-time, for weight conversion only: `pip install torch`)
- `safetensors` and `huggingface_hub` (installed with mlx-lm)

## Setup

```bash
# 1. Convert EAGLE-3 weights from PyTorch to MLX (one-time, requires torch)
python eagle_convert.py \
    --model yuhuili/EAGLE3-LLaMA3.1-Instruct-8B \
    --output eagle3-mlx

# This downloads ~850MB from HuggingFace, converts to MLX safetensors,
# and saves to eagle3-mlx/ with weights.safetensors + config.json.
```

## Usage

```bash
# Generate with EAGLE-3 + baseline comparison
python eagle_generate.py \
    --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
    --eagle-model eagle3-mlx \
    --quantize-draft 4 \
    --baseline \
    --prompt "The theory of general relativity"

# Benchmark (5 prompts, averaged)
python eagle_bench.py \
    --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
    --eagle-model eagle3-mlx \
    --quantize-draft 4 \
    --warmup 2
```

## Files

| File | Lines | Purpose |
|------|-------|---------|
| `eagle_draft.py` | 256 | EAGLE-3 draft head (`nn.Module`). Modified decoder layer with 2x hidden_size Q/K/V, reduced 32k vocab lm_head, draft-to-target vocab mapping. |
| `eagle_generate.py` | 604 | Generation loop. Custom `forward_with_hidden_states()` captures pre-layer activations from layers 2, 16, 29. Greedy single-path verification. |
| `eagle_convert.py` | 164 | Converts `yuhuili/EAGLE3-*` PyTorch checkpoints to MLX safetensors. |
| `eagle_bench.py` | 124 | Multi-prompt benchmark harness with warmup. |

## Results

M3 Ultra 96GB, LLaMA-3.1-8B-Instruct 4-bit, 128 tokens, 5 prompts averaged, 2 warmup runs.

| Configuration | EAGLE tok/s | Baseline tok/s | Speedup |
|---|---|---|---|
| 4-bit draft, all optimizations | 118.9 | 113.7 | **1.05x** |
| 4-bit draft, standard loop | 113.6 | 109.9 | 1.03x |
| fp16 draft | 106.2 | 112.6 | 0.94x |
| 8-bit draft | 111.7 | 112.3 | 1.00x |

See `results/` directory for full benchmark data and analysis.

## Key Optimizations

1. **4-bit draft quantization**: `nn.quantize(draft_model, bits=4)` cuts draft forward pass from ~0.9ms to ~0.4ms with zero accuracy loss (acceptance rate unchanged at 0.34).

2. **Skip step 2c**: Eliminates a redundant draft model call per step (~0.4ms). Compensated via RoPE position offsets (`extra_offset` parameter). Drift accumulates to 48+ positions at 256 tokens with no measurable accuracy degradation.

3. **Single `mx.eval`**: Collapses 3 GPU sync points to 1 per generation step.

## Why 1.05x (Not 3-6x Like CUDA)

On CUDA, EAGLE-3 gets 3.3-6.5x because tree verification is nearly free (batch parallelism). On Apple Silicon with a 4-bit 8B model:

- Baseline per-token time: ~8.8ms (already fast)
- Draft head cost: ~0.4ms (4-bit)
- Extra verification token: ~1ms
- Acceptance rate: 34%
- Budget: 0.34 x 8.8ms = 3.0ms saved per step
- Overhead: ~1.9ms spent per step
- Net: ~1.1ms saved = ~5% speedup

Larger or less-quantized models (where baseline is slower) should benefit more.
