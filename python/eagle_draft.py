"""EAGLE-3 Draft Head Model for MLX.

Implements the EAGLE-3 draft head architecture that uses multi-layer feature
fusion from the target model to predict future tokens. The draft head consists
of a single modified LlamaDecoderLayer where Q/K/V projections take
concatenated (embedding + fused_features) as input (2*hidden_size).

Architecture (from yuhuili/EAGLE3-LLaMA3.1-Instruct-8B checkpoint):
  fc:        Linear(3*hidden_size → hidden_size) — fuses 3 hidden state layers
  midlayer:  Modified LlamaDecoderLayer with 2*hidden_size Q/K/V input
  norm:      RMSNorm(hidden_size) — applied before lm_head
  lm_head:   Linear(hidden_size → draft_vocab_size) — reduced vocabulary
  d2t:       int64[draft_vocab_size] — offset: target_id = draft_id + d2t[draft_id]
  t2d:       bool[target_vocab_size] — mask of which target tokens appear in draft vocab
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


@dataclass
class EAGLEConfig:
    """Configuration for the EAGLE-3 draft head."""
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    draft_vocab_size: int = 32000
    target_vocab_size: int = 128256
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    # Which layers of the target model to capture hidden states from
    # These are determined by the EAGLE-3 training config
    hidden_state_layers: Tuple[int, ...] = (2, 16, 29)


class EAGLEAttention(nn.Module):
    """Modified LlamaAttention where Q/K/V take 2*hidden_size input.

    The input is a concatenation of [token_embedding, fused_hidden_features],
    giving input_dim = 2 * hidden_size = 8192 for LLaMA-3.1-8B.
    """

    def __init__(self, config: EAGLEConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = self.hidden_size // self.num_heads

        input_size = 2 * config.hidden_size  # 8192

        self.q_proj = nn.Linear(input_size, self.hidden_size, bias=False)
        self.k_proj = nn.Linear(input_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(input_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        self.rope = nn.RoPE(
            self.head_dim,
            traditional=False,
            base=config.rope_theta,
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Tuple[mx.array, mx.array]] = None,
        extra_offset: int = 0,
    ) -> Tuple[mx.array, Optional[Tuple[mx.array, mx.array]]]:
        B, L, _ = x.shape

        queries = self.q_proj(x)
        keys = self.k_proj(x)
        values = self.v_proj(x)

        # Reshape for multi-head attention
        queries = queries.reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        keys = keys.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Apply RoPE (extra_offset compensates for skipped cache entries)
        if cache is not None:
            offset = cache[0].shape[2] + extra_offset
            queries = self.rope(queries, offset=offset)
            keys = self.rope(keys, offset=offset)
            keys = mx.concatenate([cache[0], keys], axis=2)
            values = mx.concatenate([cache[1], values], axis=2)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)

        new_cache = (keys, values)

        # GQA: repeat K/V heads
        if self.num_kv_heads < self.num_heads:
            n_rep = self.num_heads // self.num_kv_heads
            keys = mx.repeat(keys, n_rep, axis=1)
            values = mx.repeat(values, n_rep, axis=1)

        scale = math.sqrt(1.0 / self.head_dim)
        output = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=scale, mask=mask,
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, self.hidden_size)
        return self.o_proj(output), new_cache


class EAGLEMidLayer(nn.Module):
    """Modified LlamaDecoderLayer for the EAGLE-3 draft head.

    Key difference from standard Llama: Q/K/V projections take 2*hidden_size
    input (concatenated token embedding + fused features). Has an extra
    hidden_norm for normalizing the fused hidden state features.
    """

    def __init__(self, config: EAGLEConfig):
        super().__init__()
        self.self_attn = EAGLEAttention(config)
        self.mlp = EAGLEMLP(config)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hidden_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self,
        embed: mx.array,
        fused_features: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Tuple[mx.array, mx.array]] = None,
        extra_offset: int = 0,
    ) -> Tuple[mx.array, Optional[Tuple[mx.array, mx.array]]]:
        # Normalize inputs separately, then concatenate for Q/K/V
        normed_embed = self.input_layernorm(embed)
        normed_features = self.hidden_norm(fused_features)
        concat_input = mx.concatenate([normed_embed, normed_features], axis=-1)

        # Self-attention with the concatenated input
        attn_out, new_cache = self.self_attn(
            concat_input, mask=mask, cache=cache, extra_offset=extra_offset,
        )
        # Residual on the fused_features (the "main" hidden state)
        h = fused_features + attn_out

        # MLP with pre-norm
        r = h
        h = self.post_attention_layernorm(h)
        h = self.mlp(h)
        h = r + h

        return h, new_cache


class EAGLEMLP(nn.Module):
    """Standard LlamaMLP: SwiGLU with gate and up projections."""

    def __init__(self, config: EAGLEConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class EAGLEDraftModel(nn.Module):
    """EAGLE-3 Draft Head Model.

    Takes 3 hidden states from specific layers of the target model,
    fuses them via a linear projection, processes through a modified
    decoder layer, and predicts the next token in a reduced vocabulary.

    Forward pass:
      1. Concatenate 3 hidden states → [B, L, 3*hidden_size]
      2. fc: project to hidden_size → fused_features [B, L, hidden_size]
      3. midlayer: attention(concat(embed, fused_features)) + MLP
      4. norm + lm_head → logits [B, L, draft_vocab_size]
    """

    def __init__(self, config: EAGLEConfig):
        super().__init__()
        self.config = config

        # Fuse 3 hidden state layers into one
        self.fc = nn.Linear(3 * config.hidden_size, config.hidden_size, bias=False)

        # Modified decoder layer
        self.midlayer = EAGLEMidLayer(config)

        # Output head
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.draft_vocab_size, bias=False)

    def __call__(
        self,
        embed: mx.array,
        hidden_states,
        mask: Optional[mx.array] = None,
        cache: Optional[Tuple[mx.array, mx.array]] = None,
        extra_offset: int = 0,
    ) -> Tuple[mx.array, Optional[Tuple[mx.array, mx.array]], mx.array]:
        """
        Args:
            embed: Token embeddings from target model [B, L, hidden_size]
            hidden_states: Either a list of 3 hidden state tensors from the
                           target model (each [B, L, hidden_size]) for the
                           first draft step, OR a single [B, L, hidden_size]
                           tensor from the draft model's own output for
                           subsequent auto-regressive draft steps.
            mask: Attention mask
            cache: KV cache tuple for the draft head's own attention
            extra_offset: RoPE position offset to compensate for skipped cache entries

        Returns:
            logits: [B, L, draft_vocab_size]
            new_cache: Updated KV cache for the draft head
            h: Hidden state [B, L, hidden_size] for feeding back into next draft step
        """
        # Fuse hidden states: list of 3 → concat + fc; single tensor → pass through
        if isinstance(hidden_states, list):
            fused = mx.concatenate(hidden_states, axis=-1)  # [B, L, 3*hidden_size]
            fused = self.fc(fused)  # [B, L, hidden_size]
        else:
            fused = hidden_states  # Already hidden_size from previous draft step

        # Run through modified decoder layer
        h, new_cache = self.midlayer(
            embed, fused, mask=mask, cache=cache, extra_offset=extra_offset,
        )

        # Project to draft vocabulary
        logits = self.lm_head(self.norm(h))
        return logits, new_cache, h

    def draft_token(
        self,
        embed: mx.array,
        hidden_states,
        cache: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> Tuple[mx.array, mx.array, Optional[Tuple[mx.array, mx.array]], mx.array]:
        """Predict a single draft token (greedy).

        Returns:
            draft_token_id: [B, 1] token ID in draft vocabulary
            logits: [B, 1, draft_vocab_size]
            new_cache: Updated KV cache
            h: Hidden state for auto-regressive drafting
        """
        logits, new_cache, h = self(embed, hidden_states, cache=cache)
        draft_token = mx.argmax(logits[:, -1:, :], axis=-1)
        return draft_token, logits, new_cache, h
