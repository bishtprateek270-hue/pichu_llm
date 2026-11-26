"""Unit tests for Pichu Tokenizer."""

import os
import pytest
from pichu.tokenizer import (
    create_pichu_tokenizer,
    train_pichu_tokenizer,
    load_pichu_tokenizer,
    benchmark_tokenizer,
    SPECIAL_TOKENS,
)


def test_tokenizer_lifecycle(tmp_path):
    save_dir = str(tmp_path / "test_pichu_tokenizer")
    corpus = [
        "<|im_start|>user\nHello Pichu!<|im_end|>\n",
        "<|im_start|>assistant\n<|think|>\nPlanning response.\n<|think|>\nPichu at your service!<|im_end|>\n",
        "Testing code: def add(a, b): return a + b\n",
        "Testing math: \\int_0^\\infty e^{-x^2} dx = \\frac{\\sqrt{\\pi}}{2}\n",
    ] * 20

    # 1. Train
    tokenizer = train_pichu_tokenizer(corpus, vocab_size=512, save_dir=save_dir)
    assert os.path.exists(os.path.join(save_dir, "tokenizer.json"))

    # 2. Load with Hugging Face PreTrainedTokenizerFast
    hf_tokenizer = load_pichu_tokenizer(save_dir)

    # 3. Special tokens check
    for special in SPECIAL_TOKENS:
        token_id = hf_tokenizer.convert_tokens_to_ids(special)
        assert token_id is not None and token_id != hf_tokenizer.unk_token_id, f"Missing special token: {special}"

    # 4. Byte fallback & Roundtrip fidelity
    test_strings = [
        "Hello, World!",
        "def pichu_train(): pass",
        "Emoji test: ⚡ Pikachu & Pichu ⚡",
        "LaTeX test: e^{i\\pi} + 1 = 0",
        "Arabic & Hindi test: مرحبا / नमस्ते",
        "<|im_start|>user\nTest prompt<|im_end|>",
    ]
    for text in test_strings:
        encoded = hf_tokenizer.encode(text)
        decoded = hf_tokenizer.decode(encoded)
        assert decoded == text, f"Fidelity mismatch! Expected '{text}', got '{decoded}'"

    # 5. Throughput benchmark
    throughput = benchmark_tokenizer(hf_tokenizer, test_strings * 100)
    assert throughput > 10000, f"Throughput {throughput} tokens/sec is below threshold!"
    print("✅ All tokenizer unit tests passed successfully!")


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        test_tokenizer_lifecycle(Path(tmp))

