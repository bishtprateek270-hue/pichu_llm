"""Pichu LLM: 1B Hybrid 1.58-Bit SSM-Transformer Core Architecture.

Built 100% from scratch with PyTorch, featuring:
- 1.58-bit ternary weight quantization (BitNet b1.58)
- Hybrid Mamba-style State-Space + Sliding-Window Attention layers
- Complete checkpoint save/resume mechanics
- Autoregressive inference engine with bounded memory state
"""

import os
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from pichu.config import PichuConfig
from pichu.modules import BitLinear, RMSNorm, PichuBlock


class PichuModel(nn.Module):
    """Core Pichu transformer-SSM backbone."""

    def __init__(self, config: PichuConfig):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = getattr(config, "gradient_checkpointing", True)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            PichuBlock(config, layer_idx=i) for i in range(config.num_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        ssm_states: Optional[List[Optional[torch.Tensor]]] = None,
        kv_caches: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
    ) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]], List[Optional[Tuple[torch.Tensor, torch.Tensor]]]]:
        x = self.embed_tokens(input_ids)

        new_ssm_states = []
        new_kv_caches = []

        for i, layer in enumerate(self.layers):
            s_state = ssm_states[i] if ssm_states is not None else None
            kv_c = kv_caches[i] if kv_caches is not None else None

            # Memory-saving gradient checkpointing during training
            if self.gradient_checkpointing and self.training and s_state is None and kv_c is None:
                def make_custom_forward(mod):
                    def custom_fwd(*inputs):
                        return mod(*inputs)
                    return custom_fwd

                x, new_s, new_kv = torch.utils.checkpoint.checkpoint(
                    make_custom_forward(layer),
                    x,
                    attention_mask,
                    None,
                    None,
                    use_reentrant=False,
                )
            else:
                x, new_s, new_kv = layer(
                    x,
                    attention_mask=attention_mask,
                    ssm_state=s_state,
                    kv_cache=kv_c,
                )
            new_ssm_states.append(new_s)
            new_kv_caches.append(new_kv)

        x = self.norm(x)
        return x, new_ssm_states, new_kv_caches


class PichuForCausalLM(nn.Module):
    """Pichu Language Model for Causal Autoregressive Pre-Training and Inference."""

    def __init__(self, config: PichuConfig):
        super().__init__()
        self.config = config
        self.model = PichuModel(config)
        self.lm_head = BitLinear(config.hidden_size, config.vocab_size, bias=False, quantize=getattr(config, "use_bitnet", False))

        # Weight tying option
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        # Parameter initialization
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, BitLinear)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def get_num_params(self, non_embedding: bool = False) -> int:
        """Returns total parameter count."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.model.embed_tokens.weight.numel()
        return n_params

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        ssm_states: Optional[List[Optional[torch.Tensor]]] = None,
        kv_caches: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
    ) -> Dict[str, torch.Tensor]:
        hidden_states, next_ssm_states, next_kv_caches = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            ssm_states=ssm_states,
            kv_caches=kv_caches,
        )

        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Shift tokens for next-token causal prediction: logits[:-1] predicts labels[1:]
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return {
            "loss": loss,
            "logits": logits,
            "ssm_states": next_ssm_states,
            "kv_caches": next_kv_caches,
        }

    # ==========================================
    # Checkpoint Saving & Resumption Engine
    # ==========================================
    def save_checkpoint(
        self,
        filepath: str,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[object] = None,
        step: int = 0,
        tokens_seen: int = 0,
        loss: float = 0.0,
    ):
        """Saves complete training checkpoint containing model, optimizer, scheduler, and step metadata."""
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        checkpoint = {
            "model_state_dict": self.state_dict(),
            "config": asdict(self.config),
            "step": step,
            "tokens_seen": tokens_seen,
            "loss": loss,
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "rng_state": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        tmp_filepath = filepath + ".tmp"
        torch.save(checkpoint, tmp_filepath)
        try:
            os.sync()
        except Exception:
            pass
        os.replace(tmp_filepath, filepath)
        print(f"💾 Checkpoint safely saved to: {filepath} (Step: {step}, Tokens: {tokens_seen:,}, Loss: {loss:.4f})")

    def load_checkpoint(
        self,
        filepath: str,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[object] = None,
        map_location: Optional[Union[str, torch.device]] = None,
    ) -> Dict[str, object]:
        """Restores model, optimizer, scheduler, and RNG state from a saved checkpoint."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Checkpoint not found at: {filepath}")

        checkpoint = torch.load(filepath, map_location=map_location or "cpu")
        self.load_state_dict(checkpoint["model_state_dict"])

        if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "rng_state" in checkpoint and checkpoint["rng_state"] is not None:
            torch.set_rng_state(checkpoint["rng_state"].cpu().to(torch.uint8))
        if "cuda_rng_state" in checkpoint and checkpoint["cuda_rng_state"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in checkpoint["cuda_rng_state"]])

        print(f"🔄 Checkpoint restored from: {filepath} (Step: {checkpoint.get('step', 0)}, Tokens: {checkpoint.get('tokens_seen', 0):,})")
        return {
            "step": checkpoint.get("step", 0),
            "tokens_seen": checkpoint.get("tokens_seen", 0),
            "loss": checkpoint.get("loss", 0.0),
        }

    # ==========================================
    # Fast Autoregressive Generation Engine
    # ==========================================
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 0.8,
        top_k: int = 50,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressive text generation with hybrid recurrent SSM and KV-cache tracking."""
        self.eval()
        curr_ids = input_ids.clone()
        ssm_states = None
        kv_caches = None

        # Prefill prompt
        outputs = self.forward(curr_ids, ssm_states=ssm_states, kv_caches=kv_caches)
        logits = outputs["logits"][:, -1, :]
        ssm_states = outputs["ssm_states"]
        kv_caches = outputs["kv_caches"]

        generated_ids = []
        for _ in range(max_new_tokens):
            if temperature > 0.0:
                logits = logits / temperature
                if top_k > 0:
                    topk_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < topk_vals[:, [-1]]] = -float("Inf")
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)

            generated_ids.append(next_token)
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

            # Fast single-step forward
            outputs = self.forward(next_token, ssm_states=ssm_states, kv_caches=kv_caches)
            logits = outputs["logits"][:, -1, :]
            ssm_states = outputs["ssm_states"]
            kv_caches = outputs["kv_caches"]

        if generated_ids:
            return torch.cat([curr_ids, torch.cat(generated_ids, dim=1)], dim=1)
        return curr_ids
