# EAGLE-3 Architecture Reference

Source: SafeAILab/EAGLE repo + yuhuili/EAGLE3-LLaMA3.1-Instruct-8B checkpoint
Paper: Li et al., arXiv:2503.01840, NeurIPS 2025

## Checkpoint Structure

File: pytorch_model.bin (850 MB), 15 weight tensors + 2 vocab mappings

```
d2t                                              [32000]               int64
fc.weight                                        [4096, 12288]         float16
lm_head.weight                                   [32000, 4096]         float16
midlayer.hidden_norm.weight                      [4096]                float16
midlayer.input_layernorm.weight                  [4096]                float16
midlayer.mlp.down_proj.weight                    [4096, 14336]         float16
midlayer.mlp.gate_proj.weight                    [14336, 4096]         float16
midlayer.mlp.up_proj.weight                      [14336, 4096]         float16
midlayer.post_attention_layernorm.weight         [4096]                float16
midlayer.self_attn.k_proj.weight                 [1024, 8192]          float16
midlayer.self_attn.o_proj.weight                 [4096, 4096]          float16
midlayer.self_attn.q_proj.weight                 [4096, 8192]          float16
midlayer.self_attn.v_proj.weight                 [1024, 8192]          float16
norm.weight                                      [4096]                float16
t2d                                              [128256]              bool
```

Config (from checkpoint config.json):
- hidden_size: 4096
- intermediate_size: 14336
- num_hidden_layers: 1 (single decoder layer)
- num_attention_heads: 32
- num_key_value_heads: 8 (GQA)
- draft_vocab_size: 32000 (vs target 128256)
- rms_norm_eps: 1e-5

## Hidden State Layer Selection

From SafeAILab/EAGLE modeling_llama_kv.py:

```python
for idx, decoder_layer in enumerate(self.layers):
    if idx == len(self.layers) - 3 or idx == len(self.layers) // 2 or idx == 2:
        all_hidden_states += (hidden_states,)
```

Formula: {2, N//2, N-3} where N = total layers

For LLaMA-3.1-8B (32 layers): layers 2, 16, 29
For Vicuna-13B (40 layers): layers 2, 20, 37
For LLaMA-3.3-70B (80 layers): layers 2, 40, 77

These are PRE-LAYER activations (hidden state before the layer executes).

## Draft Head Forward Pass

1. embed_tokens(input_ids) -> [B, S, 4096] (frozen, from base model)
2. Concatenate 3 hidden states -> [B, S, 12288]
3. fc: Linear(12288, 4096) -> [B, S, 4096] (fused features)
4. midlayer: Modified decoder layer
   - input_layernorm(embed) + hidden_norm(fused) -> concat [B, S, 8192]
   - Q/K/V projections take 8192 input (2x hidden_size)
   - Attention + residual on fused features
   - MLP (SwiGLU): gate_proj + up_proj -> SiLU -> down_proj
5. norm: RMSNorm -> [B, S, 4096]
6. lm_head: Linear(4096, 32000) -> draft logits

## Vocabulary Mapping

d2t (draft-to-target): int64[32000]
  target_id = draft_id + d2t[draft_id]
  First 95 entries are 0 (identity mapping)
  Maps all 32000 draft tokens to unique target tokens

t2d (target-to-draft): bool[128256]
  True for 32000 target tokens that have draft equivalents
  Used to check if a target token is in the draft vocabulary

## Paper Speedup Results (Table 1, temperature=0)

| Model | Dataset | EAGLE-3 Speedup |
|---|---|---|
| Vicuna 13B | HumanEval | 6.47x (max) |
| Vicuna 13B | MT-bench | 5.43x |
| LLaMA-3.1 8B | MT-bench | 4.02x |
| LLaMA-3.1 8B | HumanEval | 4.57x |
| LLaMA-3.3 70B | CNN/DM | 3.27x (min) |

All on NVIDIA GPUs with tree-based verification (width 60-64).
