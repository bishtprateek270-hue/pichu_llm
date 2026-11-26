"""Pichu LLM: Full Multi-Domain Data Scraper & Shard Generator.

Streams and blends:
- 55% FineWeb-Edu (World Facts, Science, Reasoning)
- 30% CodeParrot (Python Programming, Algorithms, Software)
- 15% Cosmopedia-v2 (Textbook Explanations & Synthetic Knowledge)

Packs into 10-Million token binary shards (.bin in uint16) with resilient checkpoints.
"""

import argparse
import itertools
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

default_hf_home = os.path.join(PROJECT_ROOT, "data", ".cache", "huggingface")
os.environ["HF_HOME"] = default_hf_home
os.environ["HF_DATASETS_CACHE"] = os.path.join(default_hf_home, "datasets")

import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from pichu.tokenizer import load_pichu_tokenizer

SHARD_SIZE = 10_000_000  # 10 Million tokens per shard


def get_checkpoint_state(checkpoint_file: str) -> dict:
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, "r") as f:
            return json.load(f)
    return {"shard_idx": 0, "total_tokens": 0, "fw_idx": 0, "code_idx": 0, "cosmo_idx": 0}


def save_checkpoint_state(checkpoint_file: str, state: dict):
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True)
    with open(checkpoint_file, "w") as f:
        json.dump(state, f, indent=2)


def multi_domain_stream_generator(state: dict):
    """Interleaves FineWeb-Edu, CodeParrot, and Cosmopedia streams in balanced ratios."""
    print("📡 Connecting to multi-domain data streams...")
    fw_stream = iter(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True))
    code_stream = iter(load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True))
    cosmo_stream = iter(load_dataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", split="train", streaming=True))

    # Fast-forward past checkpointed doc counts
    print(f"⏩ Fast-forwarding streams to checkpoint: FW #{state['fw_idx']:,}, Code #{state['code_idx']:,}, Cosmo #{state['cosmo_idx']:,}...")
    for _ in range(min(state["fw_idx"], 1000000)):
        next(fw_stream, None)
    for _ in range(min(state["code_idx"], 1000000)):
        next(code_stream, None)
    for _ in range(min(state["cosmo_idx"], 1000000)):
        next(cosmo_stream, None)

    # Interleave: 5 FineWeb docs, 3 Code docs, 2 Cosmo docs per round
    while True:
        # FineWeb
        for _ in range(5):
            try:
                doc = next(fw_stream)
                state["fw_idx"] += 1
                text = doc.get("text", "")
                if text.strip():
                    yield text
            except StopIteration:
                pass

        # Code
        for _ in range(3):
            try:
                doc = next(code_stream)
                state["code_idx"] += 1
                text = doc.get("content", "")
                if text.strip():
                    yield text
            except StopIteration:
                pass

        # Cosmo
        for _ in range(2):
            try:
                doc = next(cosmo_stream)
                state["cosmo_idx"] += 1
                text = doc.get("text", "")
                if text.strip():
                    yield text
            except StopIteration:
                pass


def prepare_full_data(
    output_dir: str = "data/shards",
    tokenizer_dir: str = "pichu_tokenizer",
    max_tokens: int = 1_000_000_000,  # 1 Billion tokens default
):
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_file = os.path.join(output_dir, "multi_domain_checkpoint.json")
    state = get_checkpoint_state(checkpoint_file)

    print("=" * 65)
    print(f"⚡ Pichu Multi-Domain Data Engine (Target: {max_tokens / 1e6:,.0f}M Tokens)")
    print("📚 Mixture: 50% FineWeb-Edu (Facts/Science) + 30% Python Code + 20% Textbooks")
    print(f"📁 Shard Output Directory: {output_dir}")
    print(f"🔄 Checkpoint: Total Tokens: {state['total_tokens']:,} | Shards: {state['shard_idx']}")
    print("=" * 65)

    tokenizer = load_pichu_tokenizer(tokenizer_dir)
    eot_token = tokenizer.convert_tokens_to_ids("<|endoftext|>")

    shard_idx = state["shard_idx"]
    total_tokens = state["total_tokens"]
    token_buffer = []

    pbar = tqdm(total=max_tokens, initial=total_tokens, unit="tokens", desc="⚡ Tokens Processed")

    def flush_shard(buffer: list, idx: int):
        shard_path = os.path.join(output_dir, f"pichu_shard_{idx:05d}.bin")
        arr = np.array(buffer, dtype=np.uint16)
        with open(shard_path, "wb") as f:
            f.write(arr.tobytes())
        print(f"\n💾 Saved Shard #{idx:05d} ({len(buffer):,} tokens) &rarr; {shard_path}")

    batch_texts = []
    BATCH_SIZE = 64

    for text in multi_domain_stream_generator(state):
        batch_texts.append(text)
        if len(batch_texts) < BATCH_SIZE:
            continue

        # Fast parallel batch tokenization across CPU cores
        encodings = tokenizer._tokenizer.encode_batch(batch_texts)
        batch_texts = []
        new_tokens_count = 0

        for enc in encodings:
            ids = enc.ids
            ids.append(eot_token)
            token_buffer.extend(ids)
            new_tokens_count += len(ids)

        total_tokens += new_tokens_count
        pbar.update(new_tokens_count)

        while len(token_buffer) >= SHARD_SIZE:
            flush_shard(token_buffer[:SHARD_SIZE], shard_idx)
            shard_idx += 1
            token_buffer = token_buffer[SHARD_SIZE:]
            state["shard_idx"] = shard_idx
            state["total_tokens"] = total_tokens
            save_checkpoint_state(checkpoint_file, state)

        if total_tokens >= max_tokens:
            break

    # Process any leftover batch_texts
    if batch_texts:
        encodings = tokenizer._tokenizer.encode_batch(batch_texts)
        new_tokens_count = 0
        for enc in encodings:
            ids = enc.ids
            ids.append(eot_token)
            token_buffer.extend(ids)
            new_tokens_count += len(ids)
        total_tokens += new_tokens_count
        pbar.update(new_tokens_count)

    # Flush remaining
    if len(token_buffer) >= 1024:
        flush_shard(token_buffer, shard_idx)
        shard_idx += 1
        state["shard_idx"] = shard_idx
        state["total_tokens"] = total_tokens
        save_checkpoint_state(checkpoint_file, state)

    pbar.close()
    print("\n🎉 Multi-domain dataset preparation complete!")
    print(f"📊 Total Shards: {shard_idx} | Total Tokens: {total_tokens:,}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pichu LLM Multi-Domain Data Preparation")
    parser.add_argument("--output_dir", type=str, default="data/shards", help="Output directory for binary shards")
    parser.add_argument("--tokenizer_dir", type=str, default="pichu_tokenizer", help="Path to trained tokenizer")
    parser.add_argument("--max_tokens", type=int, default=1_000_000_000, help="Target token count (default 1 Billion)")
    args = parser.parse_args()

    prepare_full_data(
        output_dir=args.output_dir,
        tokenizer_dir=args.tokenizer_dir,
        max_tokens=args.max_tokens,
    )
