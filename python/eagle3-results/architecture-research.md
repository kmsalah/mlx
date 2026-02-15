# EAGLE-3 Architecture Research

Research date: 2026-02-14
Source: SafeAILab/EAGLE GitHub repo (main branch) + HuggingFace yuhuili/EAGLE3-LLaMA3.1-Instruct-8B
Paper: arxiv.org/abs/2503.01840 (March 2025)

## 1. Checkpoint Format (EAGLE3-LLaMA3.1-Instruct-8B)

**File:** `pytorch_model.bin` (850 MB), 15 keys total

```
d2t                                                          [32000]               int64
fc.weight                                                    [4096, 12288]         float16
lm_head.weight                                               [32000, 4096]         float16
midlayer.hidden_norm.weight                                  [4096]                float16
midlayer.input_layernorm.weight                              [4096]                float16
midlayer.mlp.down_proj.weight                                [4096, 14336]         float16
midlayer.mlp.gate_proj.weight                                [14336, 4096]         float16
midlayer.mlp.up_proj.weight                                  [14336, 4096]         float16
midlayer.post_attention_layernorm.weight                     [4096]                float16
midlayer.self_attn.k_proj.weight                             [1024, 8192]          float16
midlayer.self_attn.o_proj.weight                             [4096, 4096]          float16
midlayer.self_attn.q_proj.weight                             [4096, 8192]          float16
midlayer.self_attn.v_proj.weight                             [1024, 8192]          float16
norm.weight                                                  [4096]                float16
t2d                                                          [128256]              bool
```

**NOT in checkpoint (loaded from base model):** `embed_tokens.weight` [128256, 4096]

**Config (config.json):**
```json
{
  "hidden_size": 4096,
  "intermediate_size": 14336,
  "num_hidden_layers": 1,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "hidden_act": "silu",
  "vocab_size": 128256,
  "draft_vocab_size": 32000,
  "rms_norm_eps": 1e-05,
  "max_position_embeddings": 2048,
  "bos_token_id": 128000,
  "eos_token_id": 128001
}
```

## 2. Draft Head Architecture (cnets.py Model class)

The EAGLE-3 draft head is a small model that generates draft tokens for speculative decoding.

### Layer Inventory

1. **embed_tokens**: `nn.Embedding(128256, 4096)` -- FROZEN, loaded from base model
2. **fc**: `nn.Linear(4096*3, 4096, bias=False)` -- Fuses 3 hidden states from base model layers
3. **midlayer**: `LlamaDecoderLayeremb` -- Single transformer decoder layer with:
   - `hidden_norm`: RMSNorm(4096)
   - `input_layernorm`: RMSNorm(4096)
   - `self_attn`: LlamaAttention with QKV input dim = 4096*2 = 8192 (concatenated embedding + hidden)
     - `q_proj`: Linear(8192, 4096, bias=False)  -- 32 heads
     - `k_proj`: Linear(8192, 1024, bias=False)   -- 8 KV heads (GQA)
     - `v_proj`: Linear(8192, 1024, bias=False)
     - `o_proj`: Linear(4096, 4096, bias=False)
   - `post_attention_layernorm`: RMSNorm(4096)
   - `mlp`: LlamaMLP
     - `gate_proj`: Linear(4096, 14336, bias=False)
     - `up_proj`: Linear(4096, 14336, bias=False)
     - `down_proj`: Linear(14336, 4096, bias=False)
4. **norm**: RMSNorm(4096) -- Applied before lm_head
5. **lm_head**: `nn.Linear(4096, 32000, bias=False)` -- Projects to draft vocab
6. **d2t**: Buffer `[32000]` int64 -- draft-to-target offset mapping
7. **t2d**: Buffer `[128256]` bool -- target-to-draft boolean mask

### Forward Pass

```python
def forward(self, hidden_states, input_ids, ...):
    # hidden_states: [B, S, 4096*3] (fused from 3 base model layers)
    # input_ids: [B, S] (target token IDs)

    inputs_embeds = self.embed_tokens(input_ids)  # [B, S, 4096], frozen

    # Project fused hidden states down to 4096
    if hidden_states.shape[-1] != inputs_embeds.shape[-1]:  # 12288 != 4096
        hidden_states = self.fc(hidden_states)  # [B, S, 4096]

    # midlayer: concatenates [input_emb, hidden_states] along last dim for attention
    # input_emb goes through input_layernorm, hidden_states through hidden_norm
    # The concatenated [8192] goes into QKV projections
    # After attention: residual + attn_output -> MLP
    layer_outputs = self.midlayer(
        input_emb=inputs_embeds,   # [B, S, 4096]
        hidden_states=hidden_states,  # [B, S, 4096]
        ...
    )
    hidden_states = layer_outputs[0]  # [B, S, 4096]
    return hidden_states, kv_cache
```

### topK_genrate (Draft Token Generation)

```python
def topK_genrate(self, hidden_states, input_ids, head, logits_processor):
    # First pass: process all accepted tokens so far through the draft model
    out_hidden, past_key_values = self(hidden_states, input_ids=input_ids, use_cache=True)
    last_hidden = out_hidden[:, -1]

    # Apply norm + lm_head to get draft logits
    last_headout = self.lm_head(self.norm(last_hidden))  # [B, 32000]
    last_p = self.logsoftmax(last_headout)

    # Top-k tokens at depth 0
    topk_index, topk_p = torch.topk(last_p, top_k, dim=-1)

    # Convert draft indices to target indices using d2t offset
    if vocab_size != draft_vocab_size:
        ss_token = topk_index + self.d2t[topk_index]  # target token IDs

    # Iterative tree expansion for `depth` levels
    for i in range(depth):
        out_hidden, past_key_values = self(input_hidden, input_ids, ...)
        last_headout = self.lm_head(self.norm(out_hidden[0]))
        # beam search with cumulative log-probs, keep top_k beams
        ...

    # Select top total_tokens candidates, build tree mask
    return draft_tokens, retrieve_indices, tree_mask, tree_position_ids
```

## 3. Multi-Layer Hidden State Fusion

### Which layers are extracted (modeling_llama_kv.py, line 1133-1139)

```python
# In LlamaModel.forward():
all_hidden_states = () if 1 else None  # ALWAYS collect (note: `if 1`)

for idx, decoder_layer in enumerate(self.layers):
    if idx == len(self.layers) - 3 or idx == len(self.layers) // 2 or idx == 2:
        all_hidden_states += (hidden_states,)
    # ... normal layer forward ...
```

**For LLaMA 3.1 8B (32 layers):**
- Layer 2 (low-level, early) -- idx == 2
- Layer 16 (mid-level, middle) -- idx == 32//2 == 16
- Layer 29 (high-level, near top) -- idx == 32-3 == 29

These are the hidden states BEFORE those layers execute (pre-layer activations).

### How fusion happens (utils.py, initialize_tree and tree_decoding)

```python
# In initialize_tree():
if model.use_eagle3:
    # outputs["hidden_states"] is a tuple of 3 tensors, each [B, S, 4096]
    hidden_states = torch.cat(outputs["hidden_states"], dim=-1)  # [B, S, 12288]

# This 12288-dim vector goes into the draft head's fc layer:
# fc: Linear(12288, 4096, bias=False) -> [B, S, 4096]
```

The same pattern appears in `tree_decoding()` and `update_inference_inputs()`.

## 4. Vocabulary Mapping (d2t / t2d)

**Problem:** LLaMA 3.1 has 128,256 tokens. The draft head only predicts over 32,000 tokens (the most common ones).

**d2t** (draft-to-target): `int64[32000]`
- `d2t[draft_id]` = offset value
- `target_id = draft_id + d2t[draft_id]`
- First 95 entries are 0 (identity mapping)
- Example: draft 95 -> target 97 (offset=2), draft 31999 -> target 128009 (offset=96010)
- All 32000 draft tokens map to unique target tokens

**t2d** (target-to-draft): `bool[128256]`
- `t2d[target_id]` = True if that target token has a draft equivalent
- 32,000 True entries, 96,256 False entries
- Used during verification: tokens not in draft vocab are handled differently

**Usage in topK_genrate:**
```python
# When generating draft tokens:
if self.config.vocab_size != self.config.draft_vocab_size:
    # Convert draft indices to target token IDs for base model verification
    ss_token.append(topk_index + self.d2t[topk_index])
    input_ids = topk_index + self.d2t[topk_index]
```

**Note:** When `vocab_size == draft_vocab_size`, d2t and t2d are deleted in ea_model.py __init__.

## 5. Inference Loop (Simplified Non-Tree Version)

The full tree version is complex. Here's the essential loop:

```
1. PREFILL: Run base model on full prompt
   - Extract hidden states from layers 2, 16, 29
   - Concatenate to [B, S, 12288]
   - Get base model logits, sample first token
   - Run draft head's topK_genrate to get draft tree

2. DECODE LOOP:
   a. Set tree_mask on base model
   b. tree_decoding: Run base model on all draft candidates simultaneously
      - Get logits for all candidates
      - Extract hidden states from layers 2, 16, 29, concat to 12288
   c. evaluate_posterior: Verify draft tokens against base model logits
      - Greedy: find longest prefix match
      - Sampling: rejection sampling
   d. update_inference_inputs: Accept verified tokens, update KV cache
      - Select accepted hidden states
      - Run draft head's topK_genrate for next draft tree
   e. Repeat until EOS or max length
```

### For a simplified (no tree, greedy) implementation:

```
1. Prefill base model, get hidden_states[2,16,29], concat to 12288
2. Sample token_0 from base logits
3. Run draft head: fc(12288->4096), midlayer, norm, lm_head -> draft logits
4. Generate K draft tokens greedily from draft head (autoregressive, using its own KV cache)
5. Run base model on all K draft tokens at once (parallel verification)
6. Find longest prefix where base agrees with draft
7. Accept those tokens, reject rest
8. Use the base model's hidden states at the last accepted position for next draft round
9. Repeat
```

## 6. Key Architecture Insights for MLX Port

1. **The draft head is tiny:** 1 transformer layer + fc + lm_head. ~425M params (mostly MLP + attention)
2. **Hidden state fusion is the key EAGLE-3 innovation:** Instead of just using the second-to-last layer (EAGLE-1/2), EAGLE-3 fuses 3 layers (low=2, mid=N//2, high=N-3)
3. **The fc layer (12288->4096) is the fusion bottleneck** -- single linear projection
4. **Attention input is doubled:** The midlayer attention takes [embedding, hidden_state] concatenated = 8192 dim input
5. **Draft vocab is smaller** than target vocab (32k vs 128k), reducing lm_head cost
6. **d2t mapping adds zero overhead** -- just an index offset tensor
7. **The draft head has its own KV cache** (separate from base model)
8. **Base model modification:** Must output hidden states from 3 specific layers (hardcoded indices)

## 7. Comparison: EAGLE-1/2 vs EAGLE-3

| Feature | EAGLE-1/2 (cnets1.py) | EAGLE-3 (cnets.py) |
|---------|----------------------|---------------------|
| Input hidden states | 1 layer (second-to-last) | 3 layers fused |
| fc input dim | hidden_size*2 | hidden_size*3 (or target_hidden_size*3) |
| Vocabulary | Same as target | Can be smaller (draft_vocab_size) |
| d2t/t2d | Not needed | Required for vocab mapping |
| Loss | Feature prediction + token | Token prediction only |
| Draft head | Identical architecture | Identical architecture |
