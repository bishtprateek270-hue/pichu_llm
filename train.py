"""Pichu LLM: Scratch Pre-Training Engine.

Trains Pichu-1B purely from scratch with random initialization.
Features:
- BitNet 1.58-bit ternary forward pass with BF16 latent master weights
- Automatic resume and persistent checkpointing (saves every N steps and on exit)
- Real-time terminal monitoring (step, loss, perplexity, tokens/sec, VRAM)
- JSONL metric logging
"""

import argparse
import glob
import json
import math
import os
import sys
import time

# Prevent CUDA memory fragmentation and system freeze on unified memory
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from pichu.config import PichuConfig
from pichu.model import PichuForCausalLM
from pichu.data import ShardedTokenDataset, get_shard_files


def get_cosine_schedule_with_warmup(optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1):
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train():
    parser = argparse.ArgumentParser(description="Pichu LLM Scratch Pre-Training")
    default_data_dir = "data/universal_shards" if os.path.exists("data/universal_shards") else "data/shards"
    parser.add_argument("--data_dir", type=str, default=default_data_dir, help="Directory containing binary shards")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size per GPU forward pass (64 for 17,600+ tokens/sec)")
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps (1 for zero-overhead single pass)")
    parser.add_argument("--seq_len", type=int, default=512, help="Context sequence length for training")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Peak learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--max_steps", type=int, default=66528, help="Total training steps (66,528 steps = 2.18B tokens at 32,768 tokens/step)")
    parser.add_argument("--warmup_steps", type=int, default=1000, help="Warmup steps")
    parser.add_argument("--save_every", type=int, default=500, help="Save checkpoint every N steps (~15 mins)")
    parser.add_argument("--log_every", type=int, default=10, help="Log metrics every N steps")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint if available")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print(f"🚀 Initializing Pichu LLM 100% From Scratch on: {device}")
    if torch.cuda.is_available():
        print(f"⚡ GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
    print("=" * 65)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    metrics_log_file = os.path.join(args.checkpoint_dir, "training_metrics.jsonl")

    # 1. Initialize Pichu Model from scratch
    config = PichuConfig(
        max_position_embeddings=args.seq_len * 2,
        sliding_window=min(1024, args.seq_len),
    )
    model = PichuForCausalLM(config).to(device)
    print(f"🧠 Total Model Parameters: {model.get_num_params():,} ({model.get_num_params(non_embedding=True):,} non-embedding)")

    # 2. Configure Optimizer with separate parameter groups for BitNet
    decay_params = []
    nodecay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "norm" in name or "bias" in name or "embed" in name:
            nodecay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, warmup_steps=args.warmup_steps, total_steps=args.max_steps
    )

    # 3. Check for Checkpoint Resumption
    start_step = 0
    total_tokens_seen = 0
    latest_ckpt = os.path.join(args.checkpoint_dir, "pichu_latest.pt")
    if args.resume and os.path.exists(latest_ckpt):
        metadata = model.load_checkpoint(latest_ckpt, optimizer=optimizer, scheduler=scheduler, map_location=device)
        start_step = metadata.get("step", 0)
        total_tokens_seen = metadata.get("tokens_seen", 0)
        print(f"🔄 Successfully resumed training at Step {start_step:,} ({total_tokens_seen:,} tokens seen).")
    else:
        print("🌱 Starting brand new training run with random parameter initialization.")

    # 4. Data Loading
    shard_files = get_shard_files(args.data_dir, split="train")
    if not shard_files:
        print(f"\n⚠️ No shards found in '{args.data_dir}'!")
        print("👉 Run this command first to download and prepare training data:")
        print("   python3 scripts/prepare_data.py --max_tokens 100000000\n")
        sys.exit(1)

    dataset = ShardedTokenDataset(shard_files, seq_len=args.seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    data_iter = iter(dataloader)

    # 5. Training Loop
    model.train()
    optimizer.zero_grad()
    accum_loss = 0.0
    start_time = time.perf_counter()
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len

    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    autocast_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    print(f"⚡ Mixed Precision: {autocast_dtype} | Gradient Checkpointing: {config.gradient_checkpointing}")

    pbar = tqdm(range(start_step, args.max_steps), initial=start_step, total=args.max_steps, desc="⚡ Training Pichu")

    try:
        for step in pbar:
            step_start = time.perf_counter()

            for _ in range(args.grad_accum):
                try:
                    x, y = next(data_iter)
                except StopIteration:
                    data_iter = iter(dataloader)
                    x, y = next(data_iter)

                x = x.to(device)

                with torch.autocast(device_type=device_type, dtype=autocast_dtype):
                    # Pass unshifted labels=x because PichuForCausalLM.forward() shifts labels by +1 internally
                    outputs = model(input_ids=x, labels=x)
                    loss = outputs["loss"] / args.grad_accum
                loss.backward()
                accum_loss += loss.item()

            # Gradient clipping and optimizer step
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            # Periodic memory cleanup to keep unified memory cool
            if (step + 1) % 50 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

            total_tokens_seen += tokens_per_step
            step_time = time.perf_counter() - step_start
            throughput = tokens_per_step / step_time if step_time > 0 else 0
            curr_loss = accum_loss
            accum_loss = 0.0

            # Update progress bar
            curr_lr = optimizer.param_groups[0]["lr"]
            perplexity = math.exp(min(curr_loss, 20.0))
            pbar.set_postfix({
                "Loss": f"{curr_loss:.4f}",
                "Ppl": f"{perplexity:.2f}",
                "Tokens": f"{total_tokens_seen / 1e6:.1f}M",
                "T/s": f"{throughput:,.0f}",
                "LR": f"{curr_lr:.2e}",
            })

            # Logging
            if (step + 1) % args.log_every == 0:
                log_entry = {
                    "step": step + 1,
                    "loss": round(curr_loss, 5),
                    "perplexity": round(perplexity, 2),
                    "tokens_seen": total_tokens_seen,
                    "throughput_tps": round(throughput, 1),
                    "learning_rate": curr_lr,
                    "timestamp": time.time(),
                }
                with open(metrics_log_file, "a") as f:
                    f.write(json.dumps(log_entry) + "\n")

            # Checkpointing
            if (step + 1) % args.save_every == 0 or (step + 1) == args.max_steps:
                step_ckpt_path = os.path.join(args.checkpoint_dir, f"pichu_step_{step + 1:06d}.pt")
                model.save_checkpoint(
                    step_ckpt_path,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step + 1,
                    tokens_seen=total_tokens_seen,
                    loss=curr_loss,
                )
                # Atomically update latest pointer without re-saving 17GB twice
                if os.path.exists(latest_ckpt) or os.path.islink(latest_ckpt):
                    os.remove(latest_ckpt)
                try:
                    os.symlink(os.path.basename(step_ckpt_path), latest_ckpt)
                except OSError:
                    import shutil
                    shutil.copyfile(step_ckpt_path, latest_ckpt)

                # Auto-prune old checkpoints to prevent disk overflow (keep last 2)
                existing_ckpts = sorted(glob.glob(os.path.join(args.checkpoint_dir, "pichu_step_*.pt")))
                if len(existing_ckpts) > 2:
                    for old_ckpt in existing_ckpts[:-2]:
                        try:
                            os.remove(old_ckpt)
                            print(f"🧹 Pruned older checkpoint to save disk: {old_ckpt}")
                        except OSError:
                            pass

        print("\n🎉 Pichu-100M Pre-Training run completed successfully!")
        final_100m_base_path = os.path.join(args.checkpoint_dir, "pichu_100m_base.pt")
        import shutil
        if 'step_ckpt_path' in locals() and os.path.exists(step_ckpt_path):
            shutil.copyfile(step_ckpt_path, final_100m_base_path)
            print(f"🏆 Permanent 100M Base Model safely stored at: {final_100m_base_path}")
    except KeyboardInterrupt:
        print("\n🛑 Pre-training interrupted by user. Saving emergency checkpoint...")
        emergency_ckpt = os.path.join(args.checkpoint_dir, "pichu_latest.pt")
        model.save_checkpoint(
            emergency_ckpt,
            optimizer=optimizer,
            scheduler=scheduler,
            step=step if 'step' in locals() else start_step,
            tokens_seen=total_tokens_seen,
            loss=curr_loss if 'curr_loss' in locals() else 0.0,
        )
        print(f"✅ Emergency checkpoint safely saved to '{emergency_ckpt}'. You can resume anytime with --resume.")


if __name__ == "__main__":
    train()

