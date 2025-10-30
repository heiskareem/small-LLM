from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import SmallLLM
from .tokenizer import SimpleTokenizer
from .train import main as train_main


def _generate(checkpoint: Path, prompt: str | None, max_new_tokens: int, temperature: float, top_k: int | None) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if not checkpoint.exists():
        print(f"Checkpoint not found: {checkpoint}")
        print("Train first: python -m small_llm train --epochs 1")
        return
    print(f"Loading checkpoint: {checkpoint}")

    ckpt = torch.load(str(checkpoint), map_location=device)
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

    if not prompt:
        try:
            prompt = input("Enter prompt: ")
        except EOFError:
            prompt = "The "

    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(device)
    out = model.generate(input_ids, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    text = tokenizer.decode(out[0].tolist())
    print("\n" + "=" * 50)
    print("PROMPT AND GENERATION")
    print("=" * 50)
    print(f"Prompt: {prompt}")
    print(f"Generated: {text}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="small_llm", description="Small LLM CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train the model")
    # Defer to train.main and let it parse the rest
    p_train.add_argument("args", nargs=argparse.REMAINDER)

    p_gen = sub.add_parser("generate", help="Generate text from a checkpoint")
    p_gen.add_argument("--checkpoint", type=Path, default=Path("models/small_llm.pth"))
    p_gen.add_argument("--prompt", type=str, default=None, help="Seed text. If omitted, prompts interactively.")
    p_gen.add_argument("--max-new-tokens", type=int, default=200)
    p_gen.add_argument("--temperature", type=float, default=0.8)
    p_gen.add_argument("--top-k", type=int, default=40)

    args = parser.parse_args(argv)

    if args.cmd == "train":
        # Pass through remaining args to the training entrypoint
        train_main(args.args or None)
    elif args.cmd == "generate":
        _generate(
            checkpoint=args.checkpoint,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()
