"""Pichu LLM: Supervised Instruction Fine-Tuning (SFT / Alignment Engine).

Transforms Pichu from a base next-token predictor into an interactive assistant like ChatGPT.
Features:
- Dual instruction stream: smoltalk (Reasoning/Facts/Explanations) + Python Code Instructions
- ChatML prompt template formatting (<|im_start|>user ... <|im_start|>assistant)
- Prompt loss masking (-100 target for user prompt so loss is ONLY computed on assistant response)
- BitNet 1.58-bit ternary forward pass with BF16 latent master weights
- Resilient saving to checkpoints/pichu_sft_*.pt
"""

import argparse
import itertools
import json
import math
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

default_hf_home = os.path.join(PROJECT_ROOT, "data", ".cache", "huggingface")
os.environ["HF_HOME"] = default_hf_home
os.environ["HF_DATASETS_CACHE"] = os.path.join(default_hf_home, "datasets")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm

from pichu.config import PichuConfig
from pichu.model import PichuForCausalLM
from pichu.tokenizer import load_pichu_tokenizer


def sft_instruction_stream(tokenizer, max_seq_len: int = 512):
    """Streams clean human conversational instructions (Alpaca-Cleaned) with ChatML masking.
    
    Zero tool calls (<tool_call>), zero synthetic API schemas. Pure conversational Q&A.
    """
    im_start = "<|im_start|>"
    im_end = "<|im_end|>"
    eot_token = tokenizer.convert_tokens_to_ids("<|endoftext|>")

    print("📡 Connecting to Clean Conversational SFT Stream (yahma/alpaca-cleaned)...")
    
    while True:
        alpaca_dataset = load_dataset("yahma/alpaca-cleaned", split="train", streaming=True)
        for sample in alpaca_dataset:
            instruction = sample.get("instruction", "").strip()
            context = sample.get("input", "").strip()
            response = sample.get("output", "").strip()

            if not instruction or not response:
                continue

            if context:
                prompt_text = f"{instruction}\n\nContext:\n{context}"
            else:
                prompt_text = instruction

            prompt_str = f"{im_start}user\n{prompt_text}{im_end}\n{im_start}assistant\n"
            response_str = f"{response}{im_end}"

            prompt_ids = tokenizer.encode(prompt_str)
            response_ids = tokenizer.encode(response_str)

            # Combined sequence
            input_ids = prompt_ids + response_ids
            # Mask user prompt with -100 so loss is only calculated on assistant answer
            labels = ([-100] * len(prompt_ids)) + response_ids

            if len(input_ids) > max_seq_len:
                input_ids = input_ids[:max_seq_len]
                labels = labels[:max_seq_len]
            elif len(input_ids) < max_seq_len:
                pad_len = max_seq_len - len(input_ids)
                input_ids = input_ids + [eot_token] * pad_len
                labels = labels + [-100] * pad_len

            yield torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


class SFTStreamDataset(IterableDataset):
    def __init__(self, tokenizer, max_seq_len: int = 512):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __iter__(self):
        return sft_instruction_stream(self.tokenizer, self.max_seq_len)


def train_sft():
    parser = argparse.ArgumentParser(description="Pichu LLM Supervised Fine-Tuning")
    parser.add_argument("--base_checkpoint", type=str, default="checkpoints/pichu_100m_base.pt", help="Pre-trained base checkpoint")
    parser.add_argument("--output_dir", type=str, default="checkpoints/sft", help="Directory to save SFT checkpoints")
    parser.add_argument("--batch_size", type=int, default=8, help="Per-forward pass batch size")
    parser.add_argument("--grad_accum", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--seq_len", type=int, default=512, help="Sequence length")
    parser.add_argument("--lr", type=float, default=3e-5, help="SFT learning rate")
    parser.add_argument("--max_steps", type=int, default=10000, help="Total SFT steps")
    parser.add_argument("--save_every", type=int, default=1000, help="Save SFT checkpoint every N steps")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print("🎯 Pichu LLM Supervised Fine-Tuning (SFT / Alignment)")
    print(f"📦 Base Checkpoint: {args.base_checkpoint}")
    print(f"🖥️ Device: {device} | LR: {args.lr} | Steps: {args.max_steps}")
    print("=" * 65)

    os.makedirs(args.output_dir, exist_ok=True)
    tokenizer = load_pichu_tokenizer("pichu_tokenizer")

    # Load Model
    config = PichuConfig(
        max_position_embeddings=args.seq_len * 2,
        sliding_window=min(1024, args.seq_len),
    )
    model = PichuForCausalLM(config).to(device)

    if os.path.exists(args.base_checkpoint):
        print(f"🔄 Loading weights from: {args.base_checkpoint}")
        model.load_checkpoint(args.base_checkpoint, map_location=device)
    else:
        print(f"⚠️ Base checkpoint '{args.base_checkpoint}' not found! Initializing fresh.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    def get_lr(step, max_steps, base_lr, warmup_steps=100, min_lr=5e-6):
        if step < warmup_steps:
            return base_lr * (step + 1) / warmup_steps
        decay_ratio = (step - warmup_steps) / max(1, (max_steps - warmup_steps))
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return min_lr + coeff * (base_lr - min_lr)

    dataset = SFTStreamDataset(tokenizer, max_seq_len=args.seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size)
    data_iter = iter(dataloader)

    model.train()
    optimizer.zero_grad()
    accum_loss = 0.0

    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    autocast_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

    metrics_file = os.path.join(args.output_dir, "sft_metrics.jsonl")
    pbar = tqdm(range(args.max_steps), desc="🎯 SFT Tuning")

    for step in pbar:
        # Cosine LR schedule
        lr = get_lr(step, args.max_steps, args.lr)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        step_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = next(data_iter)
            x, y = x.to(device), y.to(device)

            with torch.autocast(device_type=device_type, dtype=autocast_dtype):
                outputs = model(input_ids=x, labels=y)
                loss = outputs["loss"] / args.grad_accum
            loss.backward()
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()

        if (step + 1) % 50 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

        pbar.set_postfix({"Loss": f"{step_loss:.4f}", "LR": f"{lr:.2e}"})

        # Log metrics every 20 steps
        if (step + 1) % 20 == 0:
            with open(metrics_file, "a") as mf:
                mf.write(json.dumps({
                    "step": step + 1,
                    "loss": round(step_loss, 4),
                    "lr": lr,
                    "timestamp": time.time(),
                }) + "\n")

        if (step + 1) % args.save_every == 0 or (step + 1) == args.max_steps:
            save_path = os.path.join(args.output_dir, f"pichu_instruct_step_{step+1:05d}.pt")
            model.save_checkpoint(save_path, optimizer=optimizer, step=step + 1, loss=step_loss)
            latest_sft = os.path.join(args.output_dir, "pichu_instruct_latest.pt")
            if os.path.exists(latest_sft):
                os.remove(latest_sft)
            try:
                os.symlink(os.path.basename(save_path), latest_sft)
            except OSError:
                import shutil
                shutil.copyfile(save_path, latest_sft)
            print(f"\n💾 Saved SFT Checkpoint &rarr; {save_path}")

            # Prune older checkpoints to keep disk clean (keep latest 2)
            all_ckpts = sorted([
                os.path.join(args.output_dir, f)
                for f in os.listdir(args.output_dir)
                if f.startswith("pichu_instruct_step_") and f.endswith(".pt")
            ])
            if len(all_ckpts) > 2:
                for old_ckpt in all_ckpts[:-2]:
                    try:
                        os.remove(old_ckpt)
                    except OSError:
                        pass

    print("\n🎉 Pichu SFT Instruction Tuning Complete! Model is aligned to act like ChatGPT.")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    train_sft()

