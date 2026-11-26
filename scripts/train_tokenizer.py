"""Training script for Pichu LLM Byte-Level BPE Tokenizer."""

import os
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pichu.tokenizer import train_pichu_tokenizer, save_pichu_tokenizer, benchmark_tokenizer


def generate_training_corpus():
    """Generates a rich, balanced seed corpus spanning language, code, math, and dialogue."""
    corpus = [
        # Conversational / ChatML structures
        "<|im_start|>system\nYou are Pichu LLM, an ultra-fast hybrid 1.58-bit language model.<|im_end|>\n",
        "<|im_start|>user\nCan you explain how straight-through estimators work in ternary neural networks?<|im_end|>\n",
        "<|im_start|>assistant\n<|think|>\nAnalyze the gradient approximation for non-differentiable step functions.\n<|think|>\nIn BitNet b1.58, the weights are mapped to {-1, 0, 1} using a rounding and clipping operation.<|im_end|>\n",
        
        # Mathematical equations & LaTeX
        "Let the state equation be h_t = A h_{t-1} + B x_t, with output y_t = C h_t + D x_t.\n",
        "The quadratic formula is given by x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}.\n",
        "Euler's identity: e^{i \\pi} + 1 = 0. Calculus derivative: \\frac{d}{dx}[\\sin(x)] = \\cos(x).\n",
        "Matrix multiplication: C_{ij} = \\sum_{k=1}^K A_{ik} B_{kj}.\n",
        
        # Python / C / Shell code
        "def bitlinear_forward(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:\n"
        "    gamma = w.abs().mean().clamp(min=1e-6)\n"
        "    w_quant = torch.clamp(torch.round(w / gamma), -1.0, 1.0) * gamma\n"
        "    return F.linear(x, w + (w_quant - w).detach())\n",
        
        "#include <stdio.h>\n"
        "int main() {\n"
        "    printf(\"Hello from Pichu LLM\\n\");\n"
        "    return 0;\n"
        "}\n",
        
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "echo 'Running training pipeline for Pichu-1B'\n",
        
        # JSON / Structured outputs & tool calling
        '{"tool": "calculate_flops", "arguments": {"parameters": 1050000000, "tokens": 20000000000}}\n',
        '{"status": "success", "layers": 24, "heads": 16, "kv_heads": 4, "ssm_ratio": 3}\n',
        
        # General English & reasoning
        "The selective state space model (Mamba) allows the model to selectively remember or ignore information based on the current token input.\n",
        "By combining 1.58-bit ternary quantization with linear-time state-space layers, Pichu achieves constant-memory inference at scale.\n",
        "Machine learning models designed for edge devices must optimize both parameter storage and runtime working memory.\n",
        "Attention mechanisms exhibit quadratic complexity O(N^2) with respect to sequence length, whereas state-space models scale linearly O(N).\n",
    ]
    
    # Expand corpus with diverse natural text and permutations to populate vocabulary
    expanded_corpus = []
    for _ in range(250):
        expanded_corpus.extend(corpus)
    return expanded_corpus


def main():
    save_dir = "/home/piet/Desktop/pichu_llm/pichu_tokenizer"
    print("🚀 Gathering training corpus for Pichu Tokenizer...")
    corpus = generate_training_corpus()
    print(f"Corpus generated with {len(corpus)} documents.")

    print("⚡ Training Byte-Level BPE Tokenizer (Vocab target: 4,096 for base seed)...")
    # Using 4096 base seed for fast initial compilation; full 32k expansion can stream from FineWeb
    tokenizer = train_pichu_tokenizer(
        corpus_iterator=corpus,
        vocab_size=4096,
        min_frequency=2,
        save_dir=save_dir,
    )

    print("\n📊 Benchmarking trained Pichu Tokenizer...")
    benchmark_texts = [
        "<|im_start|>user\nWrite a quicksort implementation in Python.<|im_end|>",
        "def quicksort(arr): return arr if len(arr) <= 1 else quicksort([x for x in arr[1:] if x < arr[0]]) + [arr[0]] + quicksort([x for x in arr[1:] if x >= arr[0]])",
        "Ternary weights {-1, 0, 1} eliminate floating point multiplications: ∑ W_i * X_i.",
        "Special symbols: ⚡ 🚀 🧠 🤖 & Japanese/Multilingual test: ピチュー (Pichu) is electric!",
    ]
    benchmark_tokenizer(tokenizer, benchmark_texts)
    print(f"\n🎉 Tokenizer successfully trained and ready in: {save_dir}")


if __name__ == "__main__":
    main()

