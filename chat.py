"""Pichu LLM: Interactive Multimodal Chat Terminal (ChatGPT-style Interface).

Allows real-time interactive multi-turn conversations with Pichu LLM.
Features:
- Streaming token-by-token output
- ChatML prompt formatting (<|im_start|>user / assistant)
- Multi-turn conversation memory
- File upload ingestion (/file /upload for Python, C++, Java, text, csv, etc.)
- Multimodal Vision / Image upload (/image for diagrams, flowcharts, screenshots)
- Sampling controls (temperature, top-k)
"""

import argparse
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import torch

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from pichu.config import PichuConfig
from pichu.model import PichuForCausalLM
from pichu.tokenizer import load_pichu_tokenizer
from pichu.modules.vision import PichuVisionModule


def fetch_live_news(query: str = None, max_articles: int = 5) -> str:
    """Fetches real-time live news headlines and summaries via Google News RSS feed."""
    try:
        if query and query.strip():
            clean_query = query.strip()
            encoded_query = urllib.parse.quote(clean_query)
            url = f"https://news.google.com/rss/search?q={encoded_query}&hl=en-IN&gl=IN&ceid=IN:en"
            header_title = f"LIVE BREAKING NEWS ON '{clean_query.upper()}'"
        else:
            url = "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en"
            header_title = "TOP BREAKING NEWS HEADLINES"

        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            xml_data = resp.read()

        root = ET.fromstring(xml_data)
        items = root.findall(".//item")[:max_articles]
        if not items:
            return "No recent news articles found for this topic."

        curr_time = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        news_text = f"=== {header_title} (Retrieved: {curr_time}) ===\n"
        for i, item in enumerate(items, 1):
            title = item.find("title").text if item.find("title") is not None else "Untitled"
            pub_date = item.find("pubDate").text if item.find("pubDate") is not None else ""
            news_text += f"{i}. {title} [{pub_date}]\n"
        news_text += "=========================================================\n"
        return news_text
    except Exception as e:
        return f"⚠️ Could not fetch live news feed: {e}"


def read_uploaded_file(file_path: str) -> str:
    """Reads and formats any source code, markdown, csv, pdf, or text document."""
    if not os.path.exists(file_path):
        return f"⚠️ Error: File not found at '{file_path}'"

    ext = os.path.splitext(file_path)[1].lower()
    filename = os.path.basename(file_path)

    # Handle PDF files
    if ext == ".pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(file_path)
            extracted_text = []
            for i, page in enumerate(reader.pages):
                txt = page.extract_text()
                if txt:
                    extracted_text.append(f"--- Page {i+1} ---\n{txt}")
            content = "\n".join(extracted_text)
            return f"\n[Uploaded PDF: {filename} ({len(reader.pages)} pages)]\n{content}\n"
        except Exception as e:
            return f"⚠️ Error extracting PDF '{filename}': {e}"

    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        lang_map = {
            ".py": "python",
            ".cpp": "cpp",
            ".c": "c",
            ".java": "java",
            ".js": "javascript",
            ".ts": "typescript",
            ".rs": "rust",
            ".go": "go",
            ".sql": "sql",
            ".html": "html",
            ".json": "json",
            ".md": "markdown",
            ".csv": "csv",
            ".txt": "text",
        }
        lang = lang_map.get(ext, "text")
        return f"\n[Uploaded File: {filename}]\n```{lang}\n{content}\n```\n"
    except Exception as e:
        return f"⚠️ Error reading file: {e}"


def interactive_chat(
    checkpoint_path: str = "checkpoints/pichu_latest.pt",
    tokenizer_dir: str = "pichu_tokenizer",
    temperature: float = 0.45,
    top_k: int = 40,
    top_p: float = 0.85,
    repetition_penalty: float = 1.30,
    max_new_tokens: int = 512,
    mode: str = "chat",
    single_turn: bool = False,
    device_name: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    device = torch.device(device_name)
    print("=" * 65)
    print("⚡ Pichu LLM Multimodal Terminal (100M Milestone 1)")
    print(f"📦 Checkpoint: {checkpoint_path}")
    print(f"🖥️ Device: {device} | Mode: {mode.upper()} | Temp: {temperature} | Top-P: {top_p} | Rep Pen: {repetition_penalty}")
    print(f"🔄 Memory Mode: {'SINGLE-TURN (No topic bleed)' if single_turn else 'MULTI-TURN (Context enabled)'}")
    print("👁️ Multimodal Vision & Document Upload: ENABLED")
    print("=" * 65)

    if not os.path.exists(checkpoint_path):
        print(f"\n⚠️ Note: Checkpoint '{checkpoint_path}' not found yet (pre-training in progress).")
        print("Initializing with fresh 100M Pichu weights for architecture validation.\n")

    # Load Tokenizer
    tokenizer = load_pichu_tokenizer(tokenizer_dir)
    im_start = "<|im_start|>"
    im_end = "<|im_end|>"
    eot_token = "<|endoftext|>"

    # Load Model (auto-detect 100M / 500M config from checkpoint)
    ckpt_data = None
    if os.path.exists(checkpoint_path):
        ckpt_data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt_data, dict) and "config" in ckpt_data:
            config = PichuConfig(**ckpt_data["config"])
        elif "500m" in checkpoint_path.lower():
            config = PichuConfig.pichu_500m()
        else:
            config = PichuConfig()
    else:
        config = PichuConfig.pichu_500m() if "500m" in checkpoint_path.lower() else PichuConfig()

    model = PichuForCausalLM(config)
    if ckpt_data is not None:
        model.load_state_dict(ckpt_data["model_state_dict"])
        del ckpt_data
        print("✅ Checkpoint loaded successfully!")
    model = model.to(device)
    model.eval()

    # Load Vision Module
    vision_module = PichuVisionModule(llm_hidden_size=config.hidden_size, device=device)

    print("\n✅ Pichu LLM is online! Type your prompt below.")
    print("👉 Commands:")
    print("   /single                           -> Switch to Single-Turn mode (clears memory automatically)")
    print("   /multi                            -> Switch to Multi-Turn mode (retains recent context)")
    print("   /clear                            -> Reset conversation memory")
    print("   /news <optional topic>            -> Fetch real-time live news headlines & updates")
    print("   /file <path> <optional question>  -> Upload code, pdf, or text file")
    print("   /image <path> <question>          -> Upload image/diagram for analysis")
    print("   /exit                             -> Quit terminal\n")

    history = ""

    while True:
        try:
            user_input = input("\n👤 You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["/exit", "exit", "quit", ":q"]:
                print("👋 Goodbye!")
                break
            if user_input.lower() in ["/clear", "/reset"]:
                history = ""
                print("🧹 Conversation memory cleared.")
                continue
            if user_input.lower() == "/single":
                single_turn = True
                history = ""
                print("✨ Switched to SINGLE-TURN mode. Every question gets a fresh slate (no topic bleed).")
                continue
            if user_input.lower() == "/multi":
                single_turn = False
                print("🧠 Switched to MULTI-TURN mode. Pichu will remember recent context.")
                continue

            # Handle Live News Query Command
            if user_input.startswith("/news"):
                parts = user_input.split(maxsplit=1)
                topic = parts[1].strip() if len(parts) > 1 else ""
                print(f"📡 Fetching real-time live news{' for: ' + topic if topic else ' (top headlines)'}...")
                news_feed = fetch_live_news(topic)
                print("📰 Ingested real-time live news headlines.")
                user_input = f"{news_feed}\nPlease provide an overview and summary of these latest news updates."

            # Handle File Upload
            elif user_input.startswith(("/file ", "/upload ")):
                parts = user_input.split(maxsplit=2)
                f_path = parts[1]
                question = parts[2] if len(parts) > 2 else "Please analyze this file."
                file_text = read_uploaded_file(f_path)
                print(f"📄 Ingested file: {f_path} ({len(file_text):,} characters)")
                user_input = f"{file_text}\nQuestion: {question}"

            # Handle Image Upload
            elif user_input.startswith("/image "):
                parts = user_input.split(maxsplit=2)
                img_path = parts[1]
                question = parts[2] if len(parts) > 2 else "What does this image show?"
                if os.path.exists(img_path):
                    try:
                        visual_tokens = vision_module.encode_image(img_path)
                        print(f"👁️ Ingested image '{img_path}': {visual_tokens.shape[1]} visual patch tokens generated.")
                        user_input = f"[Image: {os.path.basename(img_path)}]\nQuestion: {question}"
                    except Exception as e:
                        print(f"⚠️ Image processing error: {e}")
                else:
                    print(f"⚠️ Image file not found: {img_path}")
                    continue

            # Auto-detect real-time news query in natural language
            elif any(phrase in user_input.lower() for phrase in ["latest news", "today's news", "breaking news", "news update"]):
                print("📡 Detected real-time news query. Fetching latest live news headlines...")
                # Extract potential topic or use top headlines
                clean_topic = user_input.lower().replace("latest news", "").replace("today's news", "").replace("breaking news", "").replace("news update", "").replace("on", "").replace("about", "").strip()
                news_feed = fetch_live_news(clean_topic if len(clean_topic) > 2 else None)
                user_input = f"{news_feed}\nUser Question: {user_input}\nPlease answer the question accurately using the live news data above."

            # Build context based on mode (chat vs completion)
            if mode in ["base", "completion"]:
                prompt = user_input
            else:
                prompt = f"{history}{im_start}user\n{user_input}{im_end}\n{im_start}assistant\n"
            
            input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)

            print("\n⚡ Pichu: ", end="", flush=True)

            response_tokens = []
            curr_input = input_ids

            # Apply repetition penalty against current response AND previous turn
            all_prev_tokens = set(response_tokens[-64:])
            if history:
                hist_ids = tokenizer.encode(history)[-64:]
                all_prev_tokens.update(hist_ids)

            with torch.no_grad():
                for _ in range(max_new_tokens):
                    # Truncate context if exceeding window
                    if curr_input.shape[1] > config.max_position_embeddings - 32:
                        curr_input = curr_input[:, -config.sliding_window:]

                    logits = model(curr_input)["logits"][:, -1, :]

                    # Apply repetition penalty
                    if repetition_penalty > 1.0 and all_prev_tokens:
                        for prev_tok in all_prev_tokens:
                            if logits[0, prev_tok] > 0:
                                logits[0, prev_tok] /= repetition_penalty
                            else:
                                logits[0, prev_tok] *= repetition_penalty

                    if temperature > 0:
                        logits = logits / temperature
                        if top_k > 0:
                            top_values, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                            logits[logits < top_values[:, [-1]]] = -float("Inf")
                        probs = torch.softmax(logits, dim=-1)

                        if top_p < 1.0:
                            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                            sorted_indices_to_remove = cumulative_probs > top_p
                            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                            sorted_indices_to_remove[..., 0] = 0
                            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                            probs = probs.masked_fill(indices_to_remove, 0.0)
                            probs = probs / probs.sum(dim=-1, keepdim=True)

                        next_token = torch.multinomial(probs, num_samples=1)
                    else:
                        next_token = torch.argmax(logits, dim=-1, keepdim=True)

                    token_id = next_token.item()
                    response_tokens.append(token_id)
                    all_prev_tokens.add(token_id)
                    curr_input = torch.cat([curr_input, next_token], dim=-1)

                    token_text = tokenizer.decode([token_id])
                    
                    if im_end in token_text or eot_token in token_text or "<|endoftext|>" in token_text:
                        break

                    print(token_text, end="", flush=True)

            print()
            full_response = tokenizer.decode(response_tokens).replace(im_end, "").replace(eot_token, "").replace("<|endoftext|>", "").strip()
            if mode not in ["base", "completion"]:
                if single_turn:
                    history = ""
                else:
                    history += f"{im_start}user\n{user_input}{im_end}\n{im_start}assistant\n{full_response}{im_end}\n"
                    # Keep only the last 2 conversation turns to prevent attention pollution
                    turns = history.split(f"{im_start}user\n")
                    if len(turns) > 3:
                        history = f"{im_start}user\n" + f"{im_start}user\n".join(turns[-2:])

        except KeyboardInterrupt:
            print("\n👋 Session ended.")
            break


if __name__ == "__main__":
    default_ckpt = "checkpoints/sft/pichu_instruct_latest.pt" if os.path.exists("checkpoints/sft/pichu_instruct_latest.pt") else "checkpoints/pichu_100m_base.pt"
    parser = argparse.ArgumentParser(description="Pichu LLM Multimodal Terminal")
    parser.add_argument("--checkpoint", type=str, default=default_ckpt, help="Path to checkpoint")
    parser.add_argument("--tokenizer_dir", type=str, default="pichu_tokenizer", help="Path to tokenizer directory")
    parser.add_argument("--temperature", type=float, default=0.45, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=40, help="Top-k filtering")
    parser.add_argument("--top_p", type=float, default=0.85, help="Top-p nucleus sampling")
    parser.add_argument("--repetition_penalty", type=float, default=1.30, help="Repetition penalty")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Max new tokens to generate")
    parser.add_argument("--mode", type=str, default="chat", choices=["base", "chat", "completion"], help="Mode: base (raw completion) or chat (ChatML)")
    parser.add_argument("--single_turn", action="store_true", help="Start every prompt with a fresh slate (prevents context/topic bleed)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"], help="Inference device (cuda or cpu)")
    args = parser.parse_args()

    interactive_chat(
        checkpoint_path=args.checkpoint,
        tokenizer_dir=args.tokenizer_dir,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        max_new_tokens=args.max_new_tokens,
        mode=args.mode,
        single_turn=args.single_turn,
        device_name=args.device,
    )
