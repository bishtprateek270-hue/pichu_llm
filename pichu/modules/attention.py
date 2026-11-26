"""Sliding-Window Grouped Query Attention (GQA) for Pichu LLM with Ternary BitLinear."""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from pichu.config import PichuConfig
from pichu.modules.bitlinear import BitLinear


class PichuRotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) for relative position awareness."""

    def __init__(self, dim: int, max_position_embeddings: int = 8192, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # Inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_position_embeddings)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        total_len = offset + seq_len
        if total_len > self.cos_cached.shape[0]:
            self._build_cache(total_len)
        return (
            self.cos_cached[offset:total_len].to(x.device, dtype=x.dtype),
            self.sin_cached[offset:total_len].to(x.device, dtype=x.dtype),
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # Reshape cos/sin to match (1, seq_len, 1, head_dim)
    cos = cos.unsqueeze(0).unsqueeze(2)
    sin = sin.unsqueeze(0).unsqueeze(2)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class PichuAttention(nn.Module):
    """Grouped Query Attention (GQA) with BitLinear projections and Sliding Window masking."""

    def __init__(self, config: PichuConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.sliding_window = config.sliding_window

        # BitLinear / Tensor Core projections for Query, Key, Value, Output
        quantize = getattr(config, "use_bitnet", False)
        self.q_proj = BitLinear(self.hidden_size, self.num_heads * self.head_dim, bias=False, quantize=quantize)
        self.k_proj = BitLinear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, quantize=quantize)
        self.v_proj = BitLinear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, quantize=quantize)
        self.o_proj = BitLinear(self.num_heads * self.head_dim, self.hidden_size, bias=False, quantize=quantize)

        self.rotary_emb = PichuRotaryEmbedding(
            dim=self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch_size, seq_len, _ = x.shape

        # Projections
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)

        # Apply RoPE with KV-cache offset for correct sequential positioning
        offset = kv_cache[0].shape[2] if kv_cache is not None else 0
        cos, sin = self.rotary_emb(x, seq_len, offset=offset)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # Transpose to (batch, heads, seq_len, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Handle KV cache for autoregressive inference
        if kv_cache is not None:
            prev_k, prev_v = kv_cache
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)
            # Enforce sliding window on KV cache if longer than sliding_window
            if k.shape[2] > self.sliding_window:
                k = k[:, :, -self.sliding_window :]
                v = v[:, :, -self.sliding_window :]
        new_kv_cache = (k, v)

        # Expand Key and Value for Grouped Query Attention (GQA)
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        # Sliding window causal attention with native FlashAttention-2
        total_k_len = k.shape[2]
        if attention_mask is None and (self.sliding_window is None or seq_len <= self.sliding_window) and seq_len == total_k_len:
            attn_output = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif attention_mask is None and seq_len == total_k_len:
            # Build sliding window causal mask in matching dtype
            mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=q.dtype), diagonal=1)
            if self.sliding_window is not None and seq_len > self.sliding_window:
                sliding_mask = torch.tril(torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=q.dtype), diagonal=-self.sliding_window)
                mask = mask + sliding_mask
            attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            attn_output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask, is_causal=(attention_mask is None and seq_len > 1)
            )

        # Reshape and out-projection
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        out = self.o_proj(attn_output)
        return out, new_kv_cache

