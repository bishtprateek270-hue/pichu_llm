"""Pichu LLM: Interactive Testing and Text Generation Interface.

Test your newly pre-trained 1.5B Hybrid 1.58-Bit model.
Supports streaming real-time token generation, temperature, and top-k sampling.
"""

import argparse
import os
import sys
import time
import torch

from pichu.config import PichuConfig
from pichu.model import PichuForCausalLM
from pichu.tokenizer import load_pichu_tokenizer


def generate_text_stream(
    model: PichuForCausalLM,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_k: int = 40,
    device: str = "cuda",
):
    """Generates and streams tokens directly to the terminal."""
    input_ids = tokenizer.encode(prompt)
    curr_ids = torch.tensor([input_ids], dtype=torch.long, device=device)

    model.eval()
    print(f"\n⚡ Prompt: \033[1;36m{prompt}\033[0m", end="", flush=True)
    print("\033[1;32m", end="", flush=True)  # Green color for Pichu output

    ssm_states = None
    kv_caches = None

    # Prefill prompt
    with torch.no_grad():
        outputs = model(curr_ids, ssm_states=ssm_states, kv_caches=kv_caches)
        logits = outputs["logits"][:, -1, :]
        ssm_states = outputs["ssm_states"]
        kv_caches = outputs["kv_caches"]

    generated_tokens = 0
    start_time = time.perf_counter()

    for _ in range(max_new_tokens):
        with torch.no_grad():
            if temperature > 0.0:
                scaled_logits = logits / temperature
                if top_k > 0:
                    topk_vals, _ = torch.topk(scaled_logits, min(top_k, scaled_logits.size(-1)))
                    scaled_logits[scaled_logits < topk_vals[:, [-1]]] = -float("Inf")
                probs = torch.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)

            token_id = next_token.item()
            # Stop if end of text
            if token_id == tokenizer.eos_token_id:
                break

            # Decode single token
            token_str = tokenizer.decode([token_id])
            sys.stdout.write(token_str)
            sys.stdout.flush()
            generated_tokens += 1

            # Fast single-step forward
            outputs = model(next_token, ssm_states=ssm_states, kv_caches=kv_caches)
            logits = outputs["logits"][:, -1, :]
            ssm_states = outputs["ssm_states"]
            kv_caches = outputs["kv_caches"]

    elapsed = time.perf_counter() - start_time
    tps = generated_tokens / elapsed if elapsed > 0 else 0
    print("\033[0m")  # Reset color
    print(f"\n📊 [{generated_tokens} tokens generated in {elapsed:.2f}s | {tps:.1f} tokens/sec]\n")


def main():
    parser = argparse.ArgumentParser(description="Pichu LLM Generation Test")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/pichu_latest.pt", help="Path to checkpoint")
    parser.add_argument("--tokenizer_dir", type=str, default="pichu_tokenizer", help="Path to tokenizer")
    parser.add_argument("--prompt", type=str, default=None, help="Optional one-shot prompt")
    parser.add_argument("--max_tokens", type=int, default=100, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=40, help="Top-k sampling")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 65)
    print(f"🚀 Loading Pichu LLM (1.5B Hybrid BitNet) on {device}...")
    print(f"📦 Checkpoint: {args.checkpoint}")
    print("=" * 65)

    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint '{args.checkpoint}' not found!")
        sys.exit(1)

    tokenizer = load_pichu_tokenizer(args.tokenizer_dir)
    config = PichuConfig(max_position_embeddings=1024, sliding_window=512)
    model = PichuForCausalLM(config).to(device)
    model.load_checkpoint(args.checkpoint, map_location=device)
    print("✅ Model loaded and ready!")

    if args.prompt:
        generate_text_stream(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=device,
        )
    else:
        print("\n💬 Interactive Mode: Type a prompt and press Enter. (Type 'exit' to quit)\n")
        sample_prompts = [
            "The speed of light in vacuum is",
            "Photosynthesis is the process",
            "In computer science, an algorithm is",
            "Once upon a time",
        ]
        print("💡 Ideas to try:")
        for sp in sample_prompts:
            print(f"   - {sp}")
        print("-" * 65)

        while True:
            try:
                user_input = input("\nPichu > ")
                if not user_input.strip():
                    continue
                if user_input.strip().lower() in ["exit", "quit", "q"]:
                    print("👋 Exiting.")
                    break
                generate_text_stream(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=user_input,
                    max_new_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    device=device,
                )
            except (KeyboardInterrupt, EOFError):
                print("\n👋 Exiting.")
                break


if __name__ == "__main__":
    main()

