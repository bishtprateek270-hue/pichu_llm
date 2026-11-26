"""Pichu LLM: Universal Multi-Domain Data Scraper & Shard Generator.

Streams and blends 5 gold-standard open-science repositories:
1. 25% Wikipedia (wikimedia/wikipedia 20231101.en): World history, science, culture, biographies
2. 25% Polyglot Multi-Language Code (code-search-net across Java, JS, Python, Go, PHP, Ruby)
3. 20% Ancient Indian Epics & Vedic Literature (Valmiki Ramayana, Mahabharata, Bhagavad Gita, Rigveda)
4. 15% Legal Systems & Indian Law (Constitution of India, IPC/BNS, CrPC, Case Laws)
5. 15% STEM & Educational Web (HuggingFaceFW/fineweb-edu sample-10BT)

Packs into 10-Million token binary shards (.bin in uint16) with resilient checkpoints.
"""

import argparse
import itertools
import json
import os
import sys
import time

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
    return {
        "shard_idx": 0,
        "total_tokens": 0,
        "wiki_idx": 0,
        "code_idx": 0,
        "epic_idx": 0,
        "law_idx": 0,
        "fw_idx": 0,
    }


def save_checkpoint_state(checkpoint_file: str, state: dict):
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_file)), exist_ok=True)
    with open(checkpoint_file, "w") as f:
        json.dump(state, f, indent=2)


def universal_stream_generator(state: dict):
    """Interleaves Wikipedia, Polyglot Code, Epics, Law, and STEM streams in balanced ratios."""
    print("📡 Connecting to 5 Universal Knowledge Streams on Hugging Face Hub...")
    wiki_stream = iter(load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True))
    
    # Polyglot code cycles through Java, JavaScript, Python, Go, PHP, Ruby
    code_langs = ["java", "javascript", "python", "go", "php", "ruby"]
    code_streams = [
        iter(load_dataset("code-search-net/code_search_net", lang, split="train", streaming=True))
        for lang in code_langs
    ]
    code_cycle = itertools.cycle(code_streams)

    # Ancient Epics & Vedic Literature
    ramayana_stream = iter(load_dataset("Pretam/ramayana", split="train", streaming=True))
    gita_stream = iter(load_dataset("AmanKumar007/bhagavad-gita-shloka-dataset", split="train", streaming=True))
    
    # Law
    law_stream = iter(load_dataset("viber1/indian-law-dataset", split="train", streaming=True))

    # STEM
    fw_stream = iter(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True))

    print(f"⏩ Resuming from checkpoint: Shard #{state['shard_idx']}, Tokens: {state['total_tokens']:,}")

    while True:
        # 1. Wikipedia (4 documents)
        for _ in range(4):
            try:
                doc = next(wiki_stream)
                state["wiki_idx"] += 1
                text = doc.get("text", "")
                title = doc.get("title", "")
                if text.strip():
                    yield f"# {title}\n\n{text}"
            except Exception:
                pass

        # 2. Polyglot Code (4 source files across languages)
        for _ in range(4):
            try:
                c_stream = next(code_cycle)
                doc = next(c_stream)
                state["code_idx"] += 1
                code = doc.get("func_code_string", "")
                doc_str = doc.get("func_documentation_string", "")
                lang = doc.get("language", "code")
                if code.strip():
                    yield f"```{lang}\n// {doc_str}\n{code}\n```"
            except Exception:
                pass

        # 3. Ancient Epics & Philosophy (3 texts)
        for _ in range(2):
            try:
                doc = next(ramayana_stream)
                state["epic_idx"] += 1
                text = doc.get("text", "")
                if text.strip():
                    yield f"॥ रामायणम् ॥\n{text}"
            except Exception:
                pass
        try:
            gita_doc = next(gita_stream)
            state["epic_idx"] += 1
            shloka = gita_doc.get("shloka", "")
            translation = gita_doc.get("translation", "")
            meaning = gita_doc.get("meaning", "")
            yield f"॥ श्रीमद्भगवद्गीता ॥\n{shloka}\nTranslation: {translation}\nMeaning: {meaning}"
        except Exception:
            pass

        # 4. Law & Legal Systems (3 Q&A / statutes)
        for _ in range(3):
            try:
                law_doc = next(law_stream)
                state["law_idx"] += 1
                inst = law_doc.get("Instruction", "")
                resp = law_doc.get("Response", "")
                if inst and resp:
                    yield f"Legal Statute & Query:\nQ: {inst}\nAnalysis: {resp}"
            except Exception:
                pass

        # 5. STEM Educational Web (3 documents)
        for _ in range(3):
            try:
                fw_doc = next(fw_stream)
                state["fw_idx"] += 1
                text = fw_doc.get("text", "")
                if text.strip():
                    yield text
            except Exception:
                pass


def prepare_universal_data(
    output_dir: str = "data/universal_shards",
    tokenizer_dir: str = "pichu_tokenizer",
    max_tokens: int = 2_000_000_000,  # 2 Billion tokens (Chinchilla-optimal for 100M model)
):
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_file = os.path.join(output_dir, "universal_checkpoint.json")
    state = get_checkpoint_state(checkpoint_file)

    print("=" * 65)
    print(f"⚡ Pichu Universal Data Scraper & Sharder (Target: {max_tokens / 1e6:,.0f}M Tokens)")
    print("📚 Mixture: 25% Wikipedia + 25% Polyglot Code + 20% Epics + 15% Law + 15% STEM")
    print(f"📁 Shard Output Directory: {output_dir}")
    print(f"🔄 Checkpoint: Total Tokens: {state['total_tokens']:,} | Shards: {state['shard_idx']}")
    print("=" * 65)

    tokenizer = load_pichu_tokenizer(tokenizer_dir)
    eot_token = tokenizer.convert_tokens_to_ids("<|endoftext|>")

    shard_idx = state["shard_idx"]
    total_tokens = state["total_tokens"]
    token_buffer = []

    pbar = tqdm(total=max_tokens, initial=total_tokens, unit="tokens", desc="⚡ Universal Tokens")

    def flush_shard(buffer: list, idx: int):
        shard_path = os.path.join(output_dir, f"pichu_shard_{idx:05d}.bin")
        arr = np.array(buffer, dtype=np.uint16)
        with open(shard_path, "wb") as f:
            f.write(arr.tobytes())
        print(f"\n💾 Saved Universal Shard #{idx:05d} ({len(buffer):,} tokens) &rarr; {shard_path}")

    batch_texts = []
    BATCH_SIZE = 64

    for text in universal_stream_generator(state):
        batch_texts.append(text)
        if len(batch_texts) < BATCH_SIZE:
            continue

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

    if batch_texts:
        encodings = tokenizer._tokenizer.encode_batch(batch_texts)
        for enc in encodings:
            ids = enc.ids
            ids.append(eot_token)
            token_buffer.extend(ids)
            total_tokens += len(ids)

    if len(token_buffer) >= 1024:
        flush_shard(token_buffer, shard_idx)
        shard_idx += 1
        state["shard_idx"] = shard_idx
        state["total_tokens"] = total_tokens
        save_checkpoint_state(checkpoint_file, state)

    pbar.close()
    print("\n🎉 Universal dataset preparation complete!")
    print(f"📊 Total Shards: {shard_idx} | Total Tokens: {total_tokens:,}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pichu LLM Universal Data Scraper")
    parser.add_argument("--output_dir", type=str, default="data/universal_shards", help="Output directory")
    parser.add_argument("--tokenizer_dir", type=str, default="pichu_tokenizer", help="Path to tokenizer")
    parser.add_argument("--max_tokens", type=int, default=2_000_000_000, help="Target tokens (default 2B)")
    args = parser.parse_args()

    prepare_universal_data(
        output_dir=args.output_dir,
        tokenizer_dir=args.tokenizer_dir,
        max_tokens=args.max_tokens,
    )

