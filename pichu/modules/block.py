"""Pichu LLM Hybrid Macro-Block combining SSM/Attention with Ternary SwiGLU FFN."""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from pichu.config import PichuConfig
from pichu.modules.bitlinear import BitLinear, RMSNorm
from pichu.modules.ssm import PichuSSM
from pichu.modules.attention import PichuAttention


class PichuFFN(nn.Module):
    """SwiGLU Feed-Forward Network with Ternary BitLinear Projections."""

    def __init__(self, config: PichuConfig):
        super().__init__()
        quantize = getattr(config, "use_bitnet", False)
        self.gate_proj = BitLinear(config.hidden_size, config.intermediate_size, bias=False, quantize=quantize)
        self.up_proj = BitLinear(config.hidden_size, config.intermediate_size, bias=False, quantize=quantize)
        self.down_proj = BitLinear(config.intermediate_size, config.hidden_size, bias=False, quantize=quantize)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU activation: (silu(gate) * up) -> down
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class PichuBlock(nn.Module):
    """Unified Pichu Layer Block.
    
    Dynamically routes to PichuSSM (linear-time) or PichuAttention (sliding-window)
    based on the configured hybrid interleaving schedule.
    """

    def __init__(self, config: PichuConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_attention = config.is_attention_layer(layer_idx)

        # Pre-mixer normalization & mixer layer
        self.input_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.is_attention:
            self.mixer = PichuAttention(config, layer_idx)
        else:
            self.mixer = PichuSSM(config, layer_idx)

        # Pre-FFN normalization & FFN layer
        self.post_attention_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn = PichuFFN(config)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        ssm_state: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        # 1. Mixer forward with residual
        normed_x = self.input_norm(x)
        new_ssm_state = None
        new_kv_cache = None

        if self.is_attention:
            mixer_out, new_kv_cache = self.mixer(normed_x, attention_mask=attention_mask, kv_cache=kv_cache)
        else:
            mixer_out, new_ssm_state = self.mixer(normed_x, state=ssm_state)

        x = x + mixer_out

        # 2. FFN forward with residual
        x = x + self.ffn(self.post_attention_norm(x))

        return x, new_ssm_state, new_kv_cache

