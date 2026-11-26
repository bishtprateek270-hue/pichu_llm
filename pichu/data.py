"""Pichu LLM Data Pipeline & Sharded Dataset Engine (Phase 3).

High-throughput, memory-mapped streaming dataloaders for pre-training:
- Zero-copy binary token reading (.bin format in uint16)
- Train & validation split handling
- Dynamic sequence packing with causal masking
"""

import glob
import os
from typing import List, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class ShardedTokenDataset(Dataset):
    """Memory-mapped dataset that streams packed tokens from pre-processed binary shards with zero-copy."""

    def __init__(self, shard_files: List[str], seq_len: int = 1024):
        self.seq_len = seq_len
        self.shard_files = sorted(shard_files)
        if not self.shard_files:
            raise ValueError("No shard files provided to ShardedTokenDataset!")

        # Open memory maps for all shards (cached directly in RAM by Linux page cache)
        self.shard_lengths = []
        self.shards = []
        for sf in self.shard_files:
            m = np.memmap(sf, dtype=np.uint16, mode="r")
            num_samples = len(m) // (seq_len + 1)
            self.shard_lengths.append(num_samples)
            self.shards.append(m)

        self.cumulative_lengths = np.cumsum(self.shard_lengths)
        self.total_samples = int(self.cumulative_lengths[-1]) if len(self.cumulative_lengths) > 0 else 0

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self.total_samples:
            raise IndexError(f"Index {idx} out of range for dataset of size {self.total_samples}")

        # Fast O(log N) binary search for shard index
        shard_idx = int(np.searchsorted(self.cumulative_lengths, idx, side="right"))
        prev_count = self.cumulative_lengths[shard_idx - 1] if shard_idx > 0 else 0
        local_idx = idx - prev_count

        offset = local_idx * (self.seq_len + 1)
        chunk = self.shards[shard_idx][offset : offset + self.seq_len + 1].astype(np.int64)

        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


def get_shard_files(data_dir: str, split: str = "train") -> List[str]:
    """Retrieves all binary shard paths for a given split (train or val)."""
    split_dir = os.path.join(data_dir, split)
    if os.path.exists(split_dir):
        shards = glob.glob(os.path.join(split_dir, "*.bin"))
    else:
        # Fall back to base data_dir if no subfolder
        shards = glob.glob(os.path.join(data_dir, "*.bin"))
    return sorted(shards)


def create_dataloader(
    data_dir: str,
    batch_size: int = 4,
    seq_len: int = 1024,
    split: str = "train",
    num_workers: int = 2,
) -> DataLoader:
    """Builds an optimized PyTorch DataLoader streaming from binary shards."""
    shards = get_shard_files(data_dir, split=split)
    if not shards:
        raise FileNotFoundError(f"No shard files found in '{data_dir}' for split '{split}'!")
    dataset = ShardedTokenDataset(shards, seq_len=seq_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

