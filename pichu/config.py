from dataclasses import dataclass
from typing import Optional


@dataclass
class PichuConfig:
    """Configuration class for Pichu LLM (~100M Parameter Hybrid 1.58-bit Model)."""

    # Vocabulary & sequence dimensions
    vocab_size: int = 32000
    max_position_embeddings: int = 4096
    hidden_size: int = 640
    intermediate_size: int = 1792
    num_layers: int = 12
    
    # Hybrid SSM + Attention interleaving
    # ssm_ratio = 0 means 100% Grouped-Query FlashAttention (Native Blackwell 18-hour run)
    # ssm_ratio = 3 means 3 SSM layers per 1 Attention layer
    ssm_ratio: int = 0
    sliding_window: int = 512
    
    # Attention configurations (Grouped Query Attention)
    num_attention_heads: int = 10
    num_key_value_heads: int = 2
    rope_theta: float = 10000.0
    
    # State-Space Model (SSM) configurations
    ssm_d_state: int = 16
    ssm_d_conv: int = 4
    ssm_expand: int = 2
    
    # Hardware acceleration & BitNet settings
    # use_bitnet = False runs native hardware Tensor Cores in BF16 (18.6-hour pre-training)
    use_bitnet: bool = False
    bits: float = 1.58
    activation_bits: int = 8
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    tie_word_embeddings: bool = False
    gradient_checkpointing: bool = True

    def is_attention_layer(self, layer_idx: int) -> bool:
        """Determines whether layer_idx is an Attention layer or an SSM layer."""
        if self.ssm_ratio == 0:
            return True
        period = self.ssm_ratio + 1
        return (layer_idx + 1) % period == 0

    @classmethod
    def pichu_100m(cls, **kwargs):
        """Standard 100M baseline configuration (94M total, 73M non-embedding)."""
        defaults = dict(
            vocab_size=32000,
            hidden_size=640,
            intermediate_size=1792,
            num_layers=12,
            num_attention_heads=10,
            num_key_value_heads=2,
            max_position_embeddings=4096,
            sliding_window=512,
            tie_word_embeddings=False,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def pichu_500m(cls, **kwargs):
        """Chinchilla-optimal 500M configuration (498.8M total, 416.9M non-embedding)."""
        defaults = dict(
            vocab_size=32000,
            hidden_size=1280,
            intermediate_size=3456,
            num_layers=24,
            num_attention_heads=16,
            num_key_value_heads=4,
            max_position_embeddings=4096,
            sliding_window=1024,
            tie_word_embeddings=False,
        )
        defaults.update(kwargs)
        return cls(**defaults)

