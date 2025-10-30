from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import SmallLLM
from .tokenizer import SimpleTokenizer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate text from a trained Small LLM checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/small_llm.pth"))
    parser.add_argument("--prompt", type=str, default="The ")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Loading checkpoint: {args.checkpoint}")

    ckpt = torch.load(str(args.checkpoint), map_location=device)
    cfg = ckpt["config"]

    tokenizer = SimpleTokenizer.from_mappings(
        char_to_idx=ckpt["tokenizer_char_to_idx"], idx_to_char=ckpt.get("tokenizer_idx_to_char")
    )

    model = SmallLLM(
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        d_ff=cfg["d_ff"],
        max_seq_len=cfg["max_seq_len"],
        dropout=cfg.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"]) 
    model.eval()

    input_ids = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long).to(device)
    out = model.generate(
        input_ids, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k
    )
    text = tokenizer.decode(out[0].tolist())
    print("\n" + "=" * 50)
    print("PROMPT AND GENERATION")
    print("=" * 50)
    print(f"Prompt: {args.prompt}")
    print(f"Generated: {text}")


if __name__ == "__main__":
    main()

