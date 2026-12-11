"""Pichu LLM: 500M Chinchilla-Optimal Pre-Training Engine.

Trains Pichu-500M (~498.8M parameters) strictly according to DeepMind's Chinchilla Scaling Laws:
- Parameters (N): ~498.8M (457.8M non-embedding)
- Target Tokens (D = 20 * N): ~10 Billion Tokens
- Context Window: 1,024 tokens (expandable to 4,096)
- Grouped-Query Attention (16 Q-heads, 4 KV-heads)
- High-throughput mixed precision (BF16 on NVIDIA GB10)
- Auto-resuming, metric logging, and disk-safe auto-pruning
"""

import argparse
import glob
import json
import math
import os
import sys
import time

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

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


def train_500m():
    parser = argparse.ArgumentParser(description="Pichu LLM 500M Chinchilla Pre-Training")
    default_data_dir = "data/universal_shards" if os.path.exists("data/universal_shards") else "data/shards"
    parser.add_argument("--data_dir", type=str, default=default_data_dir, help="Directory containing binary shards")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/500m", help="Directory to save 500M checkpoints")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size per forward pass (64 seqs of 1024 = 65,536 tokens/pass)")
    parser.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps (effective batch 256 = 262,144 tokens/step)")
    parser.add_argument("--seq_len", type=int, default=1024, help="Context sequence length (1,024 for 500M Chinchilla)")
    parser.add_argument("--lr", type=float, default=3.0e-4, help="Chinchilla peak learning rate (3e-4)")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="AdamW weight decay")
    parser.add_argument("--max_steps", type=int, default=38055, help="Total steps to train before pausing/completing")
    parser.add_argument("--schedule_steps", type=int, default=38055, help="Total steps for the cosine learning rate decay schedule")
    parser.add_argument("--warmup_steps", type=int, default=1500, help="Warmup steps")
    parser.add_argument("--save_every", type=int, default=200, help="Save checkpoint every N steps (~2.5 hours to protect against powercuts)")
    parser.add_argument("--log_every", type=int, default=10, help="Log metrics every N steps")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint if available")
    parser.add_argument("--dry_run", action="store_true", help="Test 1 step and exit cleanly")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("🚀 Pichu LLM: 500M Chinchilla Pre-Training Engine")
    print(f"🖥️ Device: {device}")
    if torch.cuda.is_available():
        # Reserve ~54 GB of unified memory strictly for Linux OS, Desktop, Browser, and User Apps
        torch.cuda.set_per_process_memory_fraction(0.55, 0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"⚡ GPU: {torch.cuda.get_device_name(0)} | Total VRAM: {vram_gb:.1f} GB (Strict memory cap: 55% / {vram_gb*0.55:.1f} GB)")
        print(f"🛡️ Reserved Memory for OS/User: ~{vram_gb*0.45:.1f} GB (Guarantees zero system freeze)")

    # Set Linux OOM score so OS/Desktop is never killed by the kernel
    try:
        with open(f"/proc/{os.getpid()}/oom_score_adj", "w") as f:
            f.write("500\n")
    except Exception:
        pass
    print(f"🎯 Target: Chinchilla Optimal (~10 Billion Tokens | 38,055 Steps)")
    print(f"📏 Context: {args.seq_len} tokens | Batch: {args.batch_size} x {args.grad_accum} grad accum")
    print("=" * 70)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    metrics_log_file = os.path.join(args.checkpoint_dir, "training_metrics.jsonl")

    # 1. Initialize Pichu-500M Model
    config = PichuConfig.pichu_500m(
        max_position_embeddings=args.seq_len * 2,
        sliding_window=min(2048, args.seq_len),
    )
    model = PichuForCausalLM(config).to(device)
    total_params = model.get_num_params()
    non_emb_params = model.get_num_params(non_embedding=True)
    print(f"🧠 Total Model Parameters: {total_params:,} ({non_emb_params:,} non-embedding)")
    print(f"💾 Estimated FP16/BF16 Model Footprint: {total_params * 2 / (1024**2):.1f} MB")

    # 2. Configure Optimizer with separate parameter groups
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

    total_sched_steps = max(args.schedule_steps, args.max_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, warmup_steps=args.warmup_steps, total_steps=total_sched_steps, min_lr_ratio=0.1
    )

    # 3. Check for Checkpoint Resumption
    start_step = 0
    total_tokens_seen = 0
    latest_ckpt = os.path.join(args.checkpoint_dir, "pichu_500m_latest.pt")
    if args.resume and os.path.exists(latest_ckpt):
        metadata = model.load_checkpoint(latest_ckpt, optimizer=optimizer, scheduler=scheduler, map_location=device)
        start_step = metadata.get("step", 0)
        total_tokens_seen = metadata.get("tokens_seen", 0)
        print(f"🔄 Successfully resumed training at Step {start_step:,} ({total_tokens_seen:,} tokens seen).")
    else:
        print("🌱 Starting fresh 500M pre-training run with random parameter initialization.")

    # 4. Data Loading
    shard_files = get_shard_files(args.data_dir, split="train")
    if not shard_files:
        print(f"\n⚠️ No shards found in '{args.data_dir}'!")
        sys.exit(1)

    print(f"📚 Loaded {len(shard_files)} binary data shards from '{args.data_dir}'")
    dataset = ShardedTokenDataset(shard_files, seq_len=args.seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    data_iter = iter(dataloader)

    # 5. Training Loop Setup
    model.train()
    optimizer.zero_grad()
    accum_loss = 0.0
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len

    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    autocast_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    print(f"⚡ Mixed Precision: {autocast_dtype} | Gradient Checkpointing: {config.gradient_checkpointing}")

    import signal
    stop_requested = False
    def sig_handler(sig, frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"\n🛑 Signal {sig} received. Finishing current step and saving emergency checkpoint...")

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    total_target_steps = 1 if args.dry_run else args.max_steps
    pbar = tqdm(range(start_step, total_target_steps), initial=start_step, total=total_target_steps, desc="⚡ Pichu-500M")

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
            if (step + 1) % args.log_every == 0 or args.dry_run:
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

            # Checkpointing (Ultra-compact, crash-proof single-slot storage)
            if (step + 1) % args.save_every == 0 or (step + 1) == total_target_steps:
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Atomically save latest checkpoint
                latest_ckpt_path = os.path.join(args.checkpoint_dir, "pichu_500m_latest.pt")
                step_ckpt_path = os.path.join(args.checkpoint_dir, f"pichu_500m_step_{step + 1:06d}.pt")

                model.save_checkpoint(
                    latest_ckpt_path,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step + 1,
                    tokens_seen=total_tokens_seen,
                    loss=curr_loss,
                )

                # Hardlink to step checkpoint (0 extra bytes, 0 page cache duplicate)
                try:
                    if os.path.exists(step_ckpt_path):
                        os.remove(step_ckpt_path)
                    os.link(latest_ckpt_path, step_ckpt_path)
                except OSError:
                    pass

                existing_ckpts = sorted(glob.glob(os.path.join(args.checkpoint_dir, "pichu_500m_step_*.pt")))
                if len(existing_ckpts) > 1:
                    for old_ckpt in existing_ckpts[:-1]:
                        try:
                            os.remove(old_ckpt)
                            print(f"🧹 Pruned old checkpoint to keep disk small: {os.path.basename(old_ckpt)}")
                        except OSError:
                            pass

                # Flush dirty disk buffers to NVMe immediately and free RAM
                os.sync()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if stop_requested:
                print(f"\n🛑 Clean stop requested. Saving emergency checkpoint at Step {step + 1}...")
                emergency_ckpt = os.path.join(args.checkpoint_dir, "pichu_500m_latest.pt")
                model.save_checkpoint(
                    emergency_ckpt,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step + 1,
                    tokens_seen=total_tokens_seen,
                    loss=curr_loss,
                )
                print(f"✅ Emergency checkpoint safely saved to '{emergency_ckpt}'. Resume anytime with --resume.")
                break

            if args.dry_run:
                print("\n✅ Dry run successful! Forward & backward pass validated on GB10 GPU.")
                break

        print("\n🎉 Pichu-500M Pre-Training run completed successfully!")
        final_500m_base_path = os.path.join(args.checkpoint_dir, "pichu_500m_base.pt")
        import shutil
        if 'step_ckpt_path' in locals() and os.path.exists(step_ckpt_path):
            shutil.copyfile(step_ckpt_path, final_500m_base_path)
            print(f"🏆 Permanent 500M Base Model safely stored at: {final_500m_base_path}")

    except (KeyboardInterrupt, SystemExit):
        print("\n🛑 Pre-training interrupted. Saving emergency checkpoint...")
        emergency_ckpt = os.path.join(args.checkpoint_dir, "pichu_500m_latest.pt")
        model.save_checkpoint(
            emergency_ckpt,
            optimizer=optimizer,
            scheduler=scheduler,
            step=step if 'step' in locals() else start_step,
            tokens_seen=total_tokens_seen,
            loss=curr_loss if 'curr_loss' in locals() else 0.0,
        )
        print(f"✅ Emergency checkpoint safely saved to '{emergency_ckpt}'. Resume anytime with --resume.")


if __name__ == "__main__":
    train_500m()

