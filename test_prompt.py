"""Pichu LLM: Quick Single-Prompt Generation Tester.

Usage:
    .venv/bin/python test_prompt.py "Once upon a time"
    .venv/bin/python test_prompt.py "def quicksort(arr):" --temp 0.3
"""

import argparse
import sys
import torch
from pichu.config import PichuConfig
from pichu.model import PichuForCausalLM
from pichu.tokenizer import load_pichu_tokenizer


def test_generation(prompt: str, checkpoint: str, max_tokens: int = 100, temp: float = 0.7, top_k: int = 40, rep_penalty: float = 1.15):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_pichu_tokenizer("pichu_tokenizer")
    
    config = PichuConfig()
    model = PichuForCausalLM(config).to(device)
    model.load_checkpoint(checkpoint, map_location=device)
    model.eval()

    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    curr_input = input_ids
    generated = []

    print(f"\n🧠 Prompt: {prompt}")
    print("⚡ Pichu: ", end="", flush=True)

    with torch.no_grad():
        for _ in range(max_tokens):
            if curr_input.shape[1] > config.max_position_embeddings - 32:
                curr_input = curr_input[:, -config.sliding_window:]

            logits = model(curr_input)["logits"][:, -1, :]

            if rep_penalty > 1.0 and generated:
                for t in set(generated[-64:]):
                    if logits[0, t] > 0:
                        logits[0, t] /= rep_penalty
                    else:
                        logits[0, t] *= rep_penalty

            if temp > 0:
                logits = logits / temp
                if top_k > 0:
                    top_vals, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                    logits[logits < top_vals[:, [-1]]] = -float("Inf")
                probs = torch.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            else:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)

            t_id = next_tok.item()
            generated.append(t_id)
            curr_input = torch.cat([curr_input, next_tok], dim=-1)
            t_text = tokenizer.decode([t_id])

            if "<|endoftext|>" in t_text or "<|im_end|>" in t_text:
                break
            print(t_text, end="", flush=True)
    print("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quick Prompt Tester")
    parser.add_argument("prompt", type=str, nargs="?", default="The Constitution of India is", help="Prompt text")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/pichu_100m_base.pt", help="Path to checkpoint")
    parser.add_argument("--max_tokens", type=int, default=80, help="Max new tokens")
    parser.add_argument("--temp", type=float, default=0.7, help="Temperature")
    parser.add_argument("--top_k", type=int, default=40, help="Top-K")
    parser.add_argument("--rep_penalty", type=float, default=1.15, help="Repetition penalty")
    args = parser.parse_args()

    test_generation(args.prompt, args.checkpoint, args.max_tokens, args.temp, args.top_k, args.rep_penalty)

