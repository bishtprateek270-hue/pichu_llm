"""Pichu LLM: 500M Knowledge Shard Generator.

Streams and packs high-density textbooks, encyclopedia articles, and code for Pichu-500M:
1. 40% Cosmopedia-v2 (HuggingFaceTB/cosmopedia-v2): Physics (Newton's laws), Chemistry, Biology, Math, Logic
2. 35% Full English Wikipedia (wikimedia/wikipedia 20231101.en): Geography (Nepal -> Kathmandu), History, Scriptures (Rigveda)
3. 15% Python-Edu (HuggingFaceTB/cosmopedia-v2 python-edu): High-educational code, algorithms, structures
4. 10% FineWeb-Edu (HuggingFaceFW/fineweb-edu sample-10BT): Deductive reasoning, philosophy, grammar

Packs into 10-Million token binary uint16 shards (.bin) compatible with Pichu's dataloader.
"""

import argparse
import glob
import json
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Set custom HF cache to prevent permission issues
default_hf_home = os.path.join(PROJECT_ROOT, "data", ".cache", "huggingface")
os.environ["HF_HOME"] = default_hf_home
os.environ["HF_DATASETS_CACHE"] = os.path.join(default_hf_home, "datasets")
os.makedirs(default_hf_home, exist_ok=True)

import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from pichu.tokenizer import load_pichu_tokenizer

SHARD_SIZE = 10_000_000  # 10 Million tokens per binary shard (~20MB)


def get_next_shard_idx(output_dir: str) -> int:
    """Finds the next available shard index to seamlessly continue numbering."""
    existing = sorted(glob.glob(os.path.join(output_dir, "pichu_shard_*.bin")))
    if not existing:
        return 0
    last_file = os.path.basename(existing[-1])
    try:
        # Expected format: pichu_shard_000218.bin
        parts = last_file.replace("pichu_shard_", "").replace(".bin", "")
        return int(parts) + 1
    except ValueError:
        return len(existing)


def load_state(checkpoint_file: str, default_start_shard: int) -> dict:
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "shard_idx": default_start_shard,
        "total_tokens": 0,
        "shards_generated": 0,
        "cosmo_count": 0,
        "wiki_count": 0,
        "code_count": 0,
        "fw_count": 0,
    }


def save_state(checkpoint_file: str, state: dict):
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True)
    with open(checkpoint_file, "w") as f:
        json.dump(state, f, indent=2)


def generate_knowledge_shards(
    output_dir: str = "data/universal_shards",
    target_shards: int = 300,  # 300 shards = 3 Billion additional tokens
    checkpoint_file: str = "data/prepare_knowledge_checkpoint.json",
):
    os.makedirs(output_dir, exist_ok=True)
    start_shard_idx = get_next_shard_idx(output_dir)
    state = load_state(checkpoint_file, start_shard_idx)

    print("=" * 70)
    print("📚 Pichu-500M Knowledge & Science Shard Generator")
    print(f"📁 Output Directory: {output_dir}")
    print(f"🔢 Starting Shard Index: #{state['shard_idx']} (Found {start_shard_idx} existing shards)")
    print(f"🎯 Target New Shards: {target_shards} ({target_shards * 10} Million Tokens)")
    print("=" * 70)

    tokenizer = load_pichu_tokenizer("pichu_tokenizer")
    eot_token = tokenizer.encode("<|endoftext|>")[0]

    print("📡 Connecting to High-Density Knowledge Streams...")
    # 1. Cosmopedia-v2 (Textbooks, science, physics, biology, math)
    cosmo_stream = iter(load_dataset("HuggingFaceTB/cosmopedia-v2", "cosmopedia-v2", split="train", streaming=True))
    # 2. Wikipedia (Encyclopedia, world history, geography, scriptures, religion)
    wiki_stream = iter(load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True))
    
    # 3. Polyglot Multi-Language Code (Python, Java, JavaScript, Go, PHP, Ruby)
    code_langs = ["python", "java", "javascript", "go", "php", "ruby"]
    polyglot_streams = [
        iter(load_dataset("code-search-net/code_search_net", lang, split="train", streaming=True))
        for lang in code_langs
    ]
    import itertools
    polyglot_cycle = itertools.cycle(polyglot_streams)

    # 4. Relational Databases & SQL (Queries, Joins, Schemas)
    sql_stream = iter(load_dataset("gretelai/synthetic_text_to_sql", split="train", streaming=True))

    # 5. FineWeb-Edu (Educational reasoning, essays, philosophy)
    fw_stream = iter(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True))

    token_buffer = []
    shards_done = 0
    pbar = tqdm(total=target_shards, initial=state.get("shards_generated", 0), desc="📦 Shards Generated", unit="shard")

    try:
        while shards_done < target_shards:
            batch_texts = []

            # 4x Cosmopedia (40%)
            for _ in range(4):
                try:
                    doc = next(cosmo_stream)
                    txt = doc.get("text", "")
                    if txt.strip():
                        batch_texts.append(txt)
                        state["cosmo_count"] += 1
                except StopIteration:
                    cosmo_stream = iter(load_dataset("HuggingFaceTB/cosmopedia-v2", "cosmopedia-v2", split="train", streaming=True))

            # 3x Wikipedia (35%)
            for _ in range(3):
                try:
                    doc = next(wiki_stream)
                    txt = doc.get("text", "")
                    title = doc.get("title", "")
                    if txt.strip():
                        full_entry = f"Wikipedia Article: {title}\n\n{txt}"
                        batch_texts.append(full_entry)
                        state["wiki_count"] += 1
                except StopIteration:
                    wiki_stream = iter(load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True))

            # 2x Polyglot Multi-Language Code (Python, Java, JS, Go, PHP, Ruby)
            for _ in range(2):
                try:
                    active_stream = next(polyglot_cycle)
                    doc = next(active_stream)
                    txt = doc.get("func_code_string", "") or doc.get("text", "")
                    if txt.strip():
                        batch_texts.append(txt)
                        state["code_count"] += 1
                except Exception:
                    pass

            # 1x Relational SQL Database Queries & Schemas
            try:
                sql_doc = next(sql_stream)
                q_prompt = sql_doc.get("sql_prompt", "")
                q_sql = sql_doc.get("sql", "")
                q_exp = sql_doc.get("sql_explanation", "")
                if q_sql:
                    batch_texts.append(f"-- SQL Query Task: {q_prompt}\n{q_sql}\n-- Explanation: {q_exp}")
            except Exception:
                sql_stream = iter(load_dataset("gretelai/synthetic_text_to_sql", split="train", streaming=True))

            # 1x FineWeb-Edu (10%)
            for _ in range(1):
                try:
                    doc = next(fw_stream)
                    txt = doc.get("text", "")
                    if txt.strip():
                        batch_texts.append(txt)
                        state["fw_count"] += 1
                except StopIteration:
                    fw_stream = iter(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True))

            # Tokenize batch
            for text in batch_texts:
                tokens = tokenizer.encode(text)
                if tokens:
                    token_buffer.extend(tokens)
                    token_buffer.append(eot_token)

            # Flush to binary shard if buffer reaches 10M tokens
            while len(token_buffer) >= SHARD_SIZE:
                shard_tokens = np.array(token_buffer[:SHARD_SIZE], dtype=np.uint16)
                token_buffer = token_buffer[SHARD_SIZE:]

                shard_filename = f"pichu_shard_{state['shard_idx']:06d}.bin"
                shard_filepath = os.path.join(output_dir, shard_filename)

                shard_tokens.tofile(shard_filepath)
                state["shard_idx"] += 1
                state["total_tokens"] += SHARD_SIZE
                state["shards_generated"] += 1
                shards_done += 1
                save_state(checkpoint_file, state)

                pbar.update(1)
                pbar.set_postfix({
                    "TotalToks": f"{state['total_tokens'] / 1e6:.1f}M",
                    "Shard": f"#{state['shard_idx']}",
                    "Cosmo": state["cosmo_count"],
                    "Wiki": state["wiki_count"],
                })

                if shards_done >= target_shards:
                    break

        print("\n🎉 Target knowledge shards generated successfully!")

    except KeyboardInterrupt:
        print("\n🛑 Shard generation paused by user. Progress saved.")
        save_state(checkpoint_file, state)
    finally:
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pichu 500M Knowledge Shard Generator")
    parser.add_argument("--output_dir", type=str, default="data/universal_shards", help="Directory to save shards")
    parser.add_argument("--target_shards", type=int, default=300, help="Number of 10M-token shards to generate (default: 300 = 3B tokens)")
    parser.add_argument("--checkpoint", type=str, default="data/prepare_knowledge_checkpoint.json", help="Checkpoint file path")
    args = parser.parse_args()

    generate_knowledge_shards(
        output_dir=args.output_dir,
        target_shards=args.target_shards,
        checkpoint_file=args.checkpoint,
    )

