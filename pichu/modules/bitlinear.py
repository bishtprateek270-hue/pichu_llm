import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


def weight_quant(w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Quantize weights to ternary {-1, 0, 1} using absmax with Straight-Through Estimator (STE)."""
    # Scale parameter gamma: average absolute value of weights
    gamma = w.abs().mean().clamp(min=eps)
    # Quantize and clip to {-1, 0, 1}
    w_scaled = w / gamma
    w_quant = torch.clamp(torch.round(w_scaled), -1.0, 1.0) * gamma
    # STE: forward pass uses w_quant, backward pass flows gradient directly to w
    return w + (w_quant - w).detach()


def activation_quant(x: torch.Tensor, num_bits: int = 8, eps: float = 1e-6) -> torch.Tensor:
    """Per-token absmax quantization to INT8 with Straight-Through Estimator (STE)."""
    q_max = 2 ** (num_bits - 1) - 1  # 127 for 8 bits
    # Max absolute value per token along last dimension
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    x_scaled = x * (q_max / scale)
    x_quant = torch.clamp(torch.round(x_scaled), -q_max, q_max) * (scale / q_max)
    # STE: forward uses x_quant, backward flows directly to x
    return x + (x_quant - x).detach()


class BitLinear(nn.Linear):
    """Linear layer supporting both native hardware Tensor Cores (BF16) and BitNet b1.58 quantization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        eps: float = 1e-6,
        quantize: bool = False,
    ):
        super().__init__(in_features, out_features, bias=bias)
        self.eps = eps
        self.quantize = quantize
        if self.quantize:
            self.norm = RMSNorm(in_features, eps=eps)
        else:
            self.norm = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.quantize:
            return F.linear(x, self.weight, self.bias)
        # Pre-normalization stabilizes quantization
        x_norm = self.norm(x)
        # Quantize activations to INT8
        x_q = activation_quant(x_norm, eps=self.eps)
        # Quantize weights to {-1, 0, 1}
        w_q = weight_quant(self.weight, eps=self.eps)
        # Linear projection
        out = F.linear(x_q, w_q, self.bias)
        return out

