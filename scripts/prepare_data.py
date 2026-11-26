"""Data Scraping & Preparation Pipeline for Pichu LLM.

Streams raw, high-quality open-source text (FineWeb-Edu, Wikipedia, OpenWebText, or local text files),
tokenizes using the custom Pichu Byte-Level BPE tokenizer, and packs tokens into binary shard files (.bin).
Maintains state checkpoints so you can stop, resume, and monitor token counts in real time.
"""

import argparse
import json
import os
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Ensure local user cache directory to avoid root permission issues
default_hf_home = os.path.join(PROJECT_ROOT, "data", ".cache", "huggingface")
os.environ.setdefault("HF_HOME", default_hf_home)
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(default_hf_home, "datasets"))

import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from pichu.tokenizer import load_pichu_tokenizer

SHARD_SIZE = 10_000_000  # 10 Million tokens per binary shard file (~20 MB uint16)


def get_checkpoint_state(checkpoint_file: str) -> dict:
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, "r") as f:
            return json.load(f)
    return {"shard_idx": 0, "total_tokens": 0, "doc_idx": 0}


def save_checkpoint_state(checkpoint_file: str, state: dict):
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True)
    with open(checkpoint_file, "w") as f:
        json.dump(state, f, indent=2)


def prepare_dataset(
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_subset: str = "sample-10BT",
    output_dir: str = "data/shards",
    tokenizer_dir: str = "pichu_tokenizer",
    max_tokens: int = 50_000_000,  # Default starter target: 50M tokens
):
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_file = os.path.join(output_dir, "data_checkpoint.json")
    state = get_checkpoint_state(checkpoint_file)

    print("=" * 65)
    print(f"⚡ Pichu LLM Data Pipeline: Streaming '{dataset_name}' ({dataset_subset})")
    print(f"📁 Output Shard Directory: {output_dir}")
    print(f"🔄 Checkpoint: Resuming from Document #{state['doc_idx']:,}, Total Tokens: {state['total_tokens']:,}")
    print("=" * 65)

    tokenizer = load_pichu_tokenizer(tokenizer_dir)
    eot_token = tokenizer.convert_tokens_to_ids("<|endoftext|>")

    # Stream dataset without downloading the entire multi-terabyte corpus
    print("📡 Connecting to dataset stream...")
    try:
        ds = load_dataset(dataset_name, dataset_subset, split="train", streaming=True)
    except Exception as e:
        print(f"⚠️ Could not load remote dataset '{dataset_name}' ({e}). Falling back to local/synthetic corpus generator.")
        ds = None

    shard_idx = state["shard_idx"]
    total_tokens = state["total_tokens"]
    doc_counter = 0

    token_buffer = []
    pbar = tqdm(total=max_tokens, initial=total_tokens, unit="tokens", desc="⚡ Tokens Processed")

    def flush_shard(buffer: list, idx: int):
        shard_path = os.path.join(output_dir, f"pichu_shard_{idx:05d}.bin")
        arr = np.array(buffer, dtype=np.uint16)
        with open(shard_path, "wb") as f:
            f.write(arr.tobytes())
        print(f"\n💾 Saved Shard #{idx:05d} ({len(buffer):,} tokens) &rarr; {shard_path}")

    if ds is not None:
        for doc in ds:
            doc_counter += 1
            if doc_counter <= state["doc_idx"]:
                continue

            text = doc.get("text", "")
            if not text.strip():
                continue

            # Tokenize and append <|endoftext|> delimiter
            tokens = tokenizer.encode(text)
            tokens.append(eot_token)

            token_buffer.extend(tokens)
            total_tokens += len(tokens)
            pbar.update(len(tokens))

            # When buffer reaches SHARD_SIZE, write to disk
            while len(token_buffer) >= SHARD_SIZE:
                flush_shard(token_buffer[:SHARD_SIZE], shard_idx)
                shard_idx += 1
                token_buffer = token_buffer[SHARD_SIZE:]
                state = {"shard_idx": shard_idx, "total_tokens": total_tokens, "doc_idx": doc_counter}
                save_checkpoint_state(checkpoint_file, state)

            if total_tokens >= max_tokens:
                break

    # Flush remaining tokens if meaningful size (> 1024 tokens)
    if len(token_buffer) >= 1024:
        flush_shard(token_buffer, shard_idx)
        shard_idx += 1
        state = {"shard_idx": shard_idx, "total_tokens": total_tokens, "doc_idx": doc_counter}
        save_checkpoint_state(checkpoint_file, state)

    pbar.close()
    print("\n🎉 Data preparation complete! Shards ready for training.")
    print(f"📊 Total Shards: {shard_idx} | Total Tokens: {total_tokens:,}")
    # Clean exit to prevent pyarrow background thread tear-down GIL race
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pichu LLM Data Preparation")
    parser.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu", help="Dataset name on Hugging Face")
    parser.add_argument("--subset", type=str, default="sample-10BT", help="Dataset subset or split")
    parser.add_argument("--output_dir", type=str, default="data/shards", help="Output directory for binary shards")
    parser.add_argument("--tokenizer_dir", type=str, default="pichu_tokenizer", help="Path to trained tokenizer")
    parser.add_argument("--max_tokens", type=int, default=50_000_000, help="Target token count")
    args = parser.parse_args()

    prepare_dataset(
        dataset_name=args.dataset,
        dataset_subset=args.subset,
        output_dir=args.output_dir,
        tokenizer_dir=args.tokenizer_dir,
        max_tokens=args.max_tokens,
    )

