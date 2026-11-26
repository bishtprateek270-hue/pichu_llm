"""Unit tests for Pichu Data Pipeline."""

import os
import tempfile
import numpy as np
import torch
from pichu.data import ShardedTokenDataset, create_dataloader


def test_sharded_dataset():
    with tempfile.TemporaryDirectory() as tmp_dir:
        train_dir = os.path.join(tmp_dir, "train")
        os.makedirs(train_dir, exist_ok=True)
        
        # Create 2 dummy shards
        seq_len = 64
        num_tokens_per_shard = 1000
        shard1 = os.path.join(train_dir, "shard_00000.bin")
        shard2 = os.path.join(train_dir, "shard_00001.bin")

        data1 = np.arange(num_tokens_per_shard, dtype=np.uint16)
        data2 = np.arange(num_tokens_per_shard, num_tokens_per_shard * 2, dtype=np.uint16)

        with open(shard1, "wb") as f:
            f.write(data1.tobytes())
        with open(shard2, "wb") as f:
            f.write(data2.tobytes())

        # Test dataset
        shards = [shard1, shard2]
        dataset = ShardedTokenDataset(shards, seq_len=seq_len)
        expected_samples_per_shard = num_tokens_per_shard // (seq_len + 1)
        assert len(dataset) == expected_samples_per_shard * 2

        x, y = dataset[0]
        assert x.shape == (seq_len,)
        assert y.shape == (seq_len,)
        # Check causal shift
        assert (y[:-1] == x[1:]).all(), "Causal label shift mismatch in dataset!"

        # Test DataLoader
        loader = create_dataloader(tmp_dir, batch_size=2, seq_len=seq_len, split="train", num_workers=0)
        batch_x, batch_y = next(iter(loader))
        assert batch_x.shape == (2, seq_len)
        assert batch_y.shape == (2, seq_len)
        print("✅ Data pipeline unit tests passed successfully!")


if __name__ == "__main__":
    test_sharded_dataset()

