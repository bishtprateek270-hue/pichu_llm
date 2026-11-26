"""Train Production 32,000 Vocabulary Tokenizer for Pichu LLM.

Streams diverse text across English facts (FineWeb-Edu), Python code (CodeParrot),
and textbook knowledge (Cosmopedia-v2) to train a full 32k Byte-Level BPE tokenizer.
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

default_hf_home = os.path.join(PROJECT_ROOT, "data", ".cache", "huggingface")
os.environ.setdefault("HF_HOME", default_hf_home)
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(default_hf_home, "datasets"))

from datasets import load_dataset
from pichu.tokenizer import train_pichu_tokenizer, save_pichu_tokenizer, benchmark_tokenizer


def stream_multi_domain_corpus(sample_target: int = 25000):
    """Streams a balanced multi-domain corpus: 50% FineWeb, 30% Python Code, 20% Textbooks."""
    print(f"📡 Streaming multi-domain training corpus ({sample_target:,} documents)...")

    # 1. FineWeb-Edu (Facts, Humanities, Science)
    print("   ↳ Connecting to FineWeb-Edu stream...")
    fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    fw_count = int(sample_target * 0.50)
    for i, doc in enumerate(fw_ds):
        text = doc.get("text", "")
        if text.strip():
            yield text
        if i >= fw_count:
            break

    # 2. CodeParrot (Python Code, Algorithms, Libraries)
    print("   ↳ Connecting to CodeParrot stream (Python Code)...")
    code_ds = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
    code_count = int(sample_target * 0.30)
    for i, doc in enumerate(code_ds):
        content = doc.get("content", "")
        if content.strip():
            yield content
        if i >= code_count:
            break

    # 3. Cosmopedia-v2 (Textbook Knowledge & Explanations)
    print("   ↳ Connecting to Cosmopedia-v2 stream...")
    cosmo_ds = load_dataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", split="train", streaming=True)
    cosmo_count = int(sample_target * 0.20)
    for i, doc in enumerate(cosmo_ds):
        text = doc.get("text", "")
        if text.strip():
            yield text
        if i >= cosmo_count:
            break


def main():
    save_dir = os.path.join(PROJECT_ROOT, "pichu_tokenizer")
    print("=" * 65)
    print("🚀 Training Full 32,000 Vocab Production Tokenizer for Pichu")
    print("=" * 65)

    corpus_iter = stream_multi_domain_corpus(sample_target=20000)

    print("\n⚡ Compiling Byte-Level BPE Tokenizer (Vocab Target: 32,000)...")
    tokenizer = train_pichu_tokenizer(
        corpus_iterator=corpus_iter,
        vocab_size=32000,
        min_frequency=2,
        save_dir=save_dir,
    )

    print("\n📊 Benchmarking Upgraded Tokenizer...")
    test_texts = [
        "In computer science, an algorithm is a step-by-step procedure for solving a problem.",
        "def quicksort(arr: list[int]) -> list[int]:\n    if len(arr) <= 1: return arr\n    pivot = arr[0]\n    return quicksort([x for x in arr[1:] if x < pivot]) + [pivot] + quicksort([x for x in arr[1:] if x >= pivot])",
        "Photosynthesis converts light energy into chemical energy in plants.",
        "<|im_start|>user\nWrite a binary search algorithm in Python.<|im_end|>\n<|im_start|>assistant\n<|think|>\nImplement binary search with O(log N) complexity.<|think|>",
    ]
    benchmark_tokenizer(tokenizer, test_texts)

    # Verify key words are single tokens
    from pichu.tokenizer import load_pichu_tokenizer
    tok = load_pichu_tokenizer(save_dir)
    print(f"\n🎉 Tokenizer Vocab Size: {len(tok):,} tokens!")
    for word in ["computer", "algorithm", "science", "def", "return", "class", "electricity"]:
        tok_id = tok.encode(word)
        print(f"   - '{word}' &rarr; {tok_id} (Length: {len(tok_id)} token{'s' if len(tok_id)>1 else ''})")


if __name__ == "__main__":
    main()

